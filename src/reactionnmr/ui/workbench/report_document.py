"""The report of one experiment: what it says, as plain data, and the pages Qt prints.

``collect(session)`` gathers the report from what is saved: the comparison, the amounts, the assignments. It
compares and measures nothing, so the report always says what the window says. ``document(report)`` lays the data
out as a paginated ``QTextDocument`` whose unit is one point, and ``paint(document, printer)`` draws its pages on a
printer, a PDF or the preview.

The report is short: the reaction with the structures ticked in the structure bank, in one line or a grid, each
with its marker, name and result word; under it a table with the sentence that decided each word and the ratio;
then the ratios across timepoints when there are several. ``collect(session, full=True)`` adds the details behind
it: the results as a table with the counts of signals behind each word, one page per ticked compound (numbered
drawing, shift table saying who assigned each shift, the evidence sentences, the spectrum regions that carry them),
the compounds not ticked, the amounts, what is not explained and what the app advises to run next. The strip under
the viewers (``scheme_strip``) shows the same structures as one row of tiles and reads this module's ``collect``.

Every structure on every page is drawn at one bond length (``BOND``) and placed at its own size: a row that does
not fit wraps, a wide structure gets more room, and no drawing is ever scaled.
"""
from __future__ import annotations

import base64
import math
import re
import struct
from functools import lru_cache
from datetime import date
from html import escape

import numpy as np
from PySide6.QtCore import QLineF, QLocale, QMarginsF, QRectF, QSizeF, Qt
from PySide6.QtGui import (QAbstractTextDocumentLayout, QColor, QFont, QFontMetricsF, QImage, QPageLayout, QPageSize, QPainter, QPen,
                           QTextCursor, QTextDocument, QTextFormat, QTextFrame, QTextTable)

from ... import ai_services, composition, consult, detailed, evidence, lc_table, lookalikes, result_scheme, result_text
from ..fonts import figure_font
from ..theme import COLORS, RESULT_COLORS, draw_marker, marker
from . import consult_widgets

MARGIN_IN = .5            # page margins
FOOT = 16.                # points kept under each page for the experiment's name and the page number
# Every structure of the report, in points, as ChemDraw's ACS Document 1996 settings draw it and as the ChemDraw
# export writes it: bonds 14.4 (0.508 cm), lines 0.6, atom labels 10. A numbered atom's number is smaller than its label.
BOND, LINE, LABEL, NUMBER = result_scheme.BOND, .6, 10., 5.5
DENSITY = 4               # image pixels per point (288 dpi)
GAP = 12.                 # points between two structures in a row
NAME = 88.                # points a structure's name may take before it wraps: its cell's least width
ARROW, WIDEST_ARROW, PLUS = 72., 150., 14.   # widths in points of the arrow (least, most) and of a plus sign
TEXT = 150.               # the least width of a structure's cell that carries sentences under it
MARKER = 10.              # height in points of a compound's marker beside its name
BAND = 3                  # a table of up to this many rows is never cut: a row of structures, their names, their result words
REGIONS = 4               # spectrum regions drawn for one compound
REGION = (166., 112.)     # size of one region in points
HALF_WIDTH = {"1H": .12, "13C": 2.5}   # ppm drawn to each side of a signal


# ---- what the report says ----------------------------------------------------------------------------------------

def collect(session, full=False, wait=True) -> dict:
    """The report of the session's experiment as plain data; nothing is compared or measured here.

    After the arrow stand the structures ticked in the structure bank (``structures()[i]["shown"]``; all of them
    while the session gives no such flag), whatever their word; the reactants are always drawn. ``full`` also
    gathers the shift tables and the spectrum regions of the details.

    It describes the selected timepoint when that one has been analyzed, else the reaction's own timepoint, and
    reads the comparison the window shows for it: the last one saved, also when a compound or a spectrum has
    changed since (``stale``), which the first page then says. ``wait`` False (a page in the window) takes the
    advice of Full details, the flask and the story only when the session has them, and leaves them out until
    ``changed("next steps")``, ``changed("composition")`` or ``changed("story")``.
    """
    store = session.store
    reaction = (store.list("reaction") or [{}])[-1]
    ranked = session.selected_timepoint()
    if session._screen(ranked) is None:   # the session's read of a timepoint's saved comparison; asked for as a public one
        ranked = (store.list("analysis") or [{}])[-1].get("sample_id")
    known = {item["id"]: item["known_word"] for item in store.list("candidate") if item.get("known_word")}   # water, grease: the knowns' word
    structures = named_apart([dict(item, known_word=known[item["id"]]) if item["id"] in known else item
                              for item in session.structures() if item.get("listed", True)])   # a suggestion not taken is no compound yet
    markers = {item["id"]: item["marker"] for item in structures}   # the session's number, which theme.marker draws: as on the card
    # The session's reads, kept until the next change: a fresh tubes.current reread the whole store (about 0.1 s).
    screen, amounts = session._screen(ranked), session._amounts()
    said = consult.said(store)   # what the consultation said of each structure it suggested: the model's words
    shown = next((tube for tube in (amounts or {}).get("tubes", []) if tube["sample_id"] == ranked and tube.get("measured")), None)
    scheme = result_scheme.build(   # the ratios beside the words are this timepoint's
        reaction, structures, screen, amounts and dict(amounts, tubes=[tube for tube in amounts["tubes"] if tube["start"] and tube is not shown]
                                                       + ([dict(shown, start=False)] if shown else [])),
        {item["id"]: item["origin"] for item in structures},
        drawn={item["id"] for item in structures if item.get("shown", True)})
    for item in scheme["left"] + scheme["right"] + scheme["more"]:
        item["marker"] = markers[item["id"]]
    rows = {row["candidate_id"]: row for row in (screen or {}).get("results", [])}
    spectra = [item for item in session.experiments(ranked) if item["dimension"] in (1, 2)]
    by_id = {item["id"]: item for item in structures}
    compounds = []
    alternatives = session.alternatives() if full else {}   # the consultation's proposals that share a compound's signals
    for item in scheme["right"] + scheme["more"]:
        result = session.result(item["id"], ranked) or {}
        own_page = full and item in scheme["right"] and screen is not None
        item.update(counts=result_text.counts(rows.get(item["id"])), evidence=result.get("evidence", []),
                    ratio_how=result.get("ratio_text") or "",   # for the strip's hover tips
                    source_note=consult.source_note(result))   # whose word it is (Claude decides the undecided)
        spoken = said.get(item["id"]) or {}
        compounds.append({**item, "molblock": by_id[item["id"]]["molblock"], "note": by_id[item["id"]].get("note") or "",
                          "said": {**{key: spoken.get(key) or "" for _, key in SAID},
                                   } if spoken else {},
                          "counts": result_text.counts(rows.get(item["id"])), "evidence": result.get("evidence", []),
                          "assigned": assigned_text(session.assignments(candidate_id=item["id"])),
                          "own_page": own_page,
                          "table": session.evidence_table(item["id"], ranked) if full and screen is not None else None,
                          "alternatives": [evidence.alternative_line(other) for other in alternatives.get(item["id"], [])] if full else [],
                          "shifts": shift_rows(session, item["id"], spectra, by_id[item["id"]]["molblock"]) if own_page else [],
                          "regions": regions(rows.get(item["id"]), spectra) if own_page else []})
        for region in compounds[-1]["regions"]:
            region["marker"] = item["marker"]
            region["marks"] = [[signal["ppm"]] + ([signal["ppm2"]] if signal["ppm2"] is not None else [])
                               for signal in session.predicted(item["id"], region["experiment_id"])]
    lc = lc_tables(session, ranked, markers) if full else []
    ticked = (marked([dict(item, shown=by_id[item["id"]].get("shown")) for item in scheme["right"] + scheme["more"]], rows, spectra)
              if full and screen is not None else None)
    shares = {}
    for table in lc:   # a compound's share of the first run that integrates a peak of it
        for identifier, share in lc_table.area_shares(table).items():
            shares.setdefault(identifier, {"share": share, "trace": table["trace"], "edited": table["edited"]})
    for compound in compounds:
        compound["lc_share"] = shares.get(compound["id"])
    timepoints = session.timepoints()
    look = session.lookalikes(ranked)
    # The advice is read for Full details, and for the look-alike groups, which say what would tell them apart (the
    # session works it out anew, 1.7 s on a real experiment, so not for a short report without groups).
    steps = session.next_steps(ranked, wait=wait) if full or look["groups"] else []
    lookalikes_seen = {"groups": [{"ids": group["ids"], "shared": group["shared"], "word": group.get("word"),
                                   "split": group.get("reason") or lookalikes.split_text(group["ids"], steps),
                                   "names": {identifier: by_id[identifier]["name"] for identifier in group["ids"] if identifier in by_id}}
                                  for group in look["groups"]],
                       "no_evidence": look["no_evidence"]}
    return {"lc": lc, "marked": ticked, "title": session.name, "date": date.today().isoformat(), "scheme": scheme, "compounds": compounds,
            "analyzed": screen is not None, "stale": bool(screen and screen.get("stale")),
            # Only the full report prints the advice, and the session works it out anew (1.7 s on a real experiment)
            "next": next_steps(steps) if full else {}, "lookalikes": lookalikes_seen, "ranked":next((item["name"] for item in timepoints if item["id"] == ranked), ""),
            "spectra": [item["name"] for item in spectra], "full": full, "timepoint_id": ranked,
            # the compound whose ratio is 1 in the timepoint shown: the chemist's choice, else the one the amounts took
            "reference": next((item["name"] for item in structures if shown and item["id"] == shown["measured"].get("standard")), ""),
            "timepoints": timepoint_amounts(timepoints, [dict(by_id[item["id"]], marker=item["marker"]) for item in compounds], amounts),
            "unexplained": unexplained(store, screen, amounts, structures),
            "consulted": consult_widgets.proposals_line(store),   # whether a language model proposed any structure, and why not
            # what the consultation's focused look took each distinctive unexplained signal for (nothing skipped)
            "explained": consult.explained_lines(store, {item["id"]: item["name"] for item in structures}),
            "explained_count": len(consult.explained_signals(store)),   # the signals asked, said of or not
            # the questions asked about signals and their answers: only Full details lists them (the short report stays one page)
            "asked": consult.asked_lines(store, {item["id"]: item["name"] for item in structures}) if full else [],
            # what is in the flask (the report leads with it), None before an analysis or while the window reads it
            "flask": session.composition(ranked, wait=wait) if screen is not None else None,
            # what happened in this reaction (the story, no model): Full details leads with it
            "story": (session.story(wait=wait) or []) if full and screen is not None else [],
            "detailed": detailed_section(store, structures)}   # the newest detailed analysis, None when there is none


def detailed_section(store, structures) -> dict | None:
    """The experiment's newest Analysis as the report prints it, None when there is none: ``{"at", "model", "message",
    "summary", "notes", "decisions", "compounds", "absent", "unknowns", "verdicts", "ledger", "unexplained", "retracted"}``, read from
    its record (``analysis_report.keep``). Each compound carries its ``word`` on the word scale (the word its row shows),
    ``amount`` as written or its bound, and ``check``: what the app's own comparison makes of it now
    (``detailed.check_line``), read from the structure's current result, so a stale result reads as not yet compared.
    The certain come first, then the probable, then the possible, each in the report's order."""
    record = detailed.latest(store)
    if record is None:
        return None
    states = {item["id"]: "" if not item.get("result") or item["result"].get("stale") else item["result"]["state"] for item in structures}
    placed = {compound["smiles"]: identifier for identifier, compound in (record.get("by_candidate") or {}).items()}
    report = record["report"]

    def amount(item):
        return item.get("amount") or (f"at most {item['at_most']:.2g}" if item.get("at_most") is not None else "not given")

    def check(smiles):
        return "; ".join(dict.fromkeys(detailed.check_line(states.get(placed[one], "")) if one in placed else "not listed as a structure"
                                       for one in smiles))

    # a set stands as one entry with its own word, sum and evidence, its members named under it (``analysis_report``)
    members, named = {}, {item["name"] for item in report.get("sets") or []}
    for item in report.get("compounds") or []:
        members.setdefault(item.get("set") or "", []).append(item["smiles"])
    entries = [dict(item, checked=[item["smiles"]]) for item in report.get("compounds") or [] if item.get("set") not in named] + [
        dict(item, smiles=" / ".join(members.get(item["name"], [])), role="set of " + ", ".join(item["members"]), forms_by="",
             checked=members.get(item["name"], [])) for item in report.get("sets") or []]
    compounds = sorted(entries, key=lambda item: detailed.CONFIDENCES.index(item["confidence"]))
    return {"at": (record.get("created_at") or "")[:10], "message": record.get("message") or "",
            "model": record["model"] if record.get("model") and not ai_services.is_claude(record["model"]) else "The LLM",
            "summary": report.get("summary") or "", "notes": report.get("notes") or {}, "decisions": report.get("decisions") or [],
            "compounds": [dict(item, word=detailed.WORD_OF[item["confidence"]], amount=amount(item), check=check(item["checked"]))
                          for item in compounds],
            "absent": [dict(item, amount=amount(item)) for item in report.get("absent") or []],   # looked for, not there, with the bound
            "unknowns": report.get("unknowns") or [],   # what no structure was written for, by its fragment
            "verdicts": report.get("verdicts") or {},   # the run's verdict for every listed compound
            "ledger": report.get("ledger") or [],   # every 1H signal above the noise and its owner
            "unexplained": report.get("unexplained") or [], "retracted": report.get("retracted") or []}


NOTE_HEADINGS = (("what changed", "What the new spectra changed"), ("what happened", "What happened"),
                 ("isomer ratios", "Ratios of isomers"),
                 ("contradicts the scheme", "Where the data contradict the scheme"), ("mass balance", "Mass balance by group"),
                 ("co-products", "What each step releases, and where it went"), ("duplicates and controls", "Duplicates and controls"),
                 ("next experiment", "The experiments that would settle what is open, most valuable first"))


def detailed_html(section) -> str:
    """The Analysis as one stretch of the report: its summary, the sample and the basis of the amounts, the decisions
    the reading rests on, each compound with the word its row shows, amount, the app's check and its evidence, what was
    looked for and is not there, the verdict on every listed compound, the owner of every signal (the peak ledger), what
    is unexplained, the mass balance and the report's other notes."""
    def paragraphs(key):
        return "".join(f"<p>{escape(item['text'])}</p>" for item in (section["notes"].get(key) or []))

    parts = ["<h2>Full analysis</h2>",
             f'<p class="small">{escape(section["model"])} worked through the spectra and runs of this experiment'
             + (f' on {escape(section["at"])}' if section["at"] else "") + f'. {escape(section["message"])} What follows is its report. '
             "Its word and amount lead in the rows of Structures; “The app's check” says what the app's own comparison of predicted "
             "shifts and masses with the spectra makes of each compound, a second opinion.</p>"]
    if section["summary"]:
        parts += [f'<p class="lead">{f"<b>{escape(label)}</b> " if label else ""}{escape(words)}</p>'
                  for label, words in detailed.summary_parts(section["summary"])]
    if section["notes"].get("sample and amount basis"):
        parts.append("<h3>The sample and the basis of the amounts</h3>" + paragraphs("sample and amount basis"))
    if section["notes"].get("data and quality"):
        parts.append("<h3>Data and quality</h3>" + paragraphs("data and quality"))
    if section.get("decisions"):   # what another analyst could have chosen otherwise
        parts.append("<h3>Decisions the reading rests on</h3>" + "".join(f"<p>{escape(text)}</p>" for text in section["decisions"]))
    compounds = section["compounds"]
    if compounds:
        parts.append('<h3>Compounds</h3>' + _table(
            ["Compound", "Word", "Amount", "Basis of the amount", "The app's check"],
            [[f'<span class="name">{escape(item["name"])}</span><br><span class="small">{escape(item["role"])}</span>',
              escape(item["word"]), escape(item["amount"]), escape(item["amount_basis"]), escape(item["check"])]
             for item in compounds], widths=(24, 10, 12, 28, 26)))
        for item in compounds:
            # the word is the app's rule on the kinds of evidence the entry rests on; Claude's own word beside it where it differs
            claude = item.get("claude_confidence") or item["confidence"]
            word = item["confidence"] + (f" by the app's rule on {', '.join(item['rests_on']) or 'no stated evidence'}" if "rests_on" in item else "")
            word += f"; {claude} by the LLM" if claude != item["confidence"] else ""
            parts.append(f'<h3>{escape(item["name"])}</h3><p class="small">{escape(item["smiles"])} · {escape(word)}'
                         + (f': {escape(item["reason"])}' if item["reason"] else "") + '</p>'
                         + (f'<p>Forms by: {escape(item["forms_by"])}</p>' if item.get("forms_by") else "")
                         + (f'<p>{escape(detailed.configuration_text(item))}</p>' if detailed.configuration_text(item) else "")
                         + (_table(["Nucleus", "Shift", "Assignment"],
                                   [[escape(entry["technique"]), escape(entry["observed"]), escape(entry["shows"])] for entry in item["evidence"]],
                                   widths=(13, 47, 40)) if item["evidence"] else ""))
    else:
        parts.append("<p>No compound was recorded.</p>")
    if section.get("unknowns"):   # no structure drawn: what is established, its amount, what it could be and what was tried
        parts.append("<h3>Unknowns</h3>" + _table(
            ["Unknown", "Amount", "Basis of the amount", "What it could be", "Tried"],
            [[f'<span class="name">Unknown: {escape(item["fragment"])}</span>', escape(item["amount"] or "not given"), escape(item["amount_basis"]),
              escape("; ".join(f"{one['smiles']}: {one['settles']}" for one in item["candidates"])),
              escape(item["tried"] + (f" Named by: {item['named_by']}." if item["named_by"] else ""))] for item in section["unknowns"]],
            widths=(26, 10, 22, 24, 18)))
    if section.get("absent"):
        parts.append("<h3>Looked for and not found</h3>" + _table(
            ["Compound", "At most", "On what"],
            [[f'<span class="name">{escape(item["name"])}</span>', escape(item["amount"]), escape(item["amount_basis"] or item["reason"])]
             for item in section["absent"]], widths=(34, 16, 50)))
    verdicts = section.get("verdicts") or {}
    if verdicts:   # none of the listed compounds is left out: present, absent with its bound, or not examined
        parts.append("<h3>Every listed compound</h3>" + _table(
            ["Compound", "Verdict", "On what"],
            [[escape(entry.get("name") or label), escape(entry["verdict"]), escape(entry.get("basis") or "")] for label, entry in verdicts.items()],
            widths=(34, 16, 50)))
    ledger = section.get("ledger") or []
    if ledger:   # every signal above the noise and its owner: nothing is left out silently
        counts = {}
        for row in ledger:
            counts[row["state"]] = counts.get(row["state"], 0) + 1
        parts.append("<h3>Peak ledger</h3><p>Every ¹H signal above the noise and its owner: "
                     + ", ".join(f"{count} {state}" for state, count in counts.items()) + ".</p>" + _table(
            ["Signal", "Size", "Ended as", "Whose, or what", "Note"],
            [[f"{row['ppm']:.3f} {escape(row['pattern'])}<br><span class=\"small\">{escape(row['id'])}</span>", escape(row["size"]), escape(row["state"]),
              escape(row.get("by") or ""), escape(row.get("note") or "")] for row in ledger], widths=(13, 12, 17, 26, 32)))
    if section["unexplained"]:
        parts.append('<h3>Signals not explained</h3>' + _table(
            ["Where", "Size", "What it could be", "What would settle it"],
            [[f'{escape(item["technique"])} {escape(item["position"])}', escape(item["size"]), escape(item["could_be"]), escape(item["settle_by"])]
             for item in section["unexplained"]], widths=(20, 16, 34, 30)))
    for key, heading in NOTE_HEADINGS:
        if section["notes"].get(key):
            parts.append(f"<h3>{heading}</h3>" + paragraphs(key))
    if section["notes"].get("open question"):
        parts.append("<h3>Open questions and what would settle them</h3>" + _table(
            ["Open question", "What would settle it"],
            [[escape(item["text"]), escape(item["settle_by"])] for item in section["notes"]["open question"]], widths=(55, 45)))
    if section["retracted"]:
        parts.append("<h3>Considered and ruled out</h3>" + "".join(
            f'<p><span class="name">{escape(item["name"])}</span>: {escape(item["disproved_by"])}</p>' for item in section["retracted"]))
    return "".join(parts)


def detailed_page(section, scale: float = 1.) -> str:
    """``detailed_html`` as a document of its own, in the report's style (the detailed analysis's window shows it).
    ``scale``: the print's type sizes times this, for reading on a screen."""
    import re
    return re.sub(r"font-size: ([\d.]+)px", lambda found: f"font-size: {float(found.group(1)) * scale:.1f}px", _page([detailed_html(section)]))


def lc_tables(session, timepoint_id, markers) -> list[dict]:
    """The integrated peak table of each LC-MS run of the timepoint, as the LC-MS viewer shows it, the chemist's edits
    and assignments included (``lc_table.integration_table``, which the viewer draws from too), with each row's
    structure marker; runs that integrate nothing are left out."""
    tables = []
    for run in session.experiments(timepoint_id):
        if run["kind"] != "LC-MS":
            continue
        table = lc_table.integration_table(session, run["id"])
        if table["rows"]:
            rows = [dict(row, marker=markers.get(row["structure_id"] or (row["proposed"] or {}).get("structure_id"))) for row in table["rows"]]
            tables.append(dict(table, rows=rows, name=run.get("source_name") or run["name"]))
    return tables


def named_apart(structures) -> list[dict]:
    """The structures, with the molecular formula added to a name that two of them share, as the structure bank
    does ("Ester hydrolysis product (C9H8O2)"): a rule of the listing names every product of one reaction alike."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    names = [item["name"] for item in structures]

    def formula(item):
        mol = Chem.MolFromSmiles(item["smiles"] or "")
        return f" ({CalcMolFormula(mol, separateIsotopes=True)})" if mol is not None else ""

    return [dict(item, name=item["name"] + formula(item)) if item["name"] and names.count(item["name"]) > 1 else item for item in structures]


def next_steps(rows) -> dict:
    """The app's advice on what to run next (``session.next_steps``), grouped by what is open; empty when there is none.

    ``{"stale", "cases": [{"open", "steps": [{"head", "lines", "checked"}]}], "acquisition"}``: per open case the
    experiments, solvents and other measurements predicted to help, each with its sentences and with what that kind
    of advice was checked on; then advice on acquiring the same spectrum differently. The words are the session's.
    """
    cases, acquisition = {}, []
    for row in rows:
        if row["kind"] == "acquisition" or not row["open"]:
            acquisition.append(": ".join(filter(None, (row["run"], row["sentence"]))))
            continue
        head = (f'{row["run"]}: {row["sentence"]}' if row["kind"] == "other" and row["run"] else
                row["sentence"].removeprefix(row["open"]).strip() if row["kind"] == "none" else row["sentence"])
        cases.setdefault(row["open"], []).append({"head": head, "lines": list(row["details"]), "checked": row["checked"]})
    if not cases and not acquisition:
        return {}
    return {"stale": any(row["stale"] for row in rows), "acquisition": acquisition,
            "cases": [{"open": still_open, "steps": steps} for still_open, steps in cases.items()]}


def assigned_text(assignments) -> str:
    """"2 signals assigned by the chemist, 3 signals matched by the app"; a part whose count is 0 is left out."""
    parts = []
    for who, words in (("chemist", "assigned by the chemist"), ("analysis", "assigned by the analysis"), ("app", "matched by the app")):
        count = sum(1 for item in assignments if item["by"] == who)
        if count:
            parts.append(f"{count} signal{'' if count == 1 else 's'} {words}")
    return ", ".join(parts)


def _atoms(assignment) -> list[int]:
    """The assigned atoms as places in the drawing, whether they are stored as indices or as "atom-3"."""
    if assignment.get("atoms") is not None:
        return list(assignment["atoms"])
    return [int(str(atom).split(":")[0].rsplit("-", 1)[-1]) for atom in assignment.get("atom_ids") or []]


def shift_rows(session, candidate_id, spectra, molblock) -> list[dict]:
    """A compound's shift table: one row per atom, or per set of atoms with the same shifts.

    ``{"atoms": "C2, C6", "indices", "h_predicted", "h_measured", "c_predicted", "c_measured", "by", "stale"}``.
    Predicted shifts are those the comparison used; measured ones are the assigned peaks in the ¹H, ¹³C and one-bond
    ¹H–¹³C spectra of the timepoint the compounds were compared with; ``by`` is "chemist", "app", both or "" (not
    assigned); ``stale`` says the chemist assigned it in a spectrum that has changed since.
    """
    from rdkit import Chem
    from ...multispectral import hc_kind

    predicted, measured, by, stale = {"1H": {}, "13C": {}}, {"1H": {}, "13C": {}}, {}, set()
    for spectrum in spectra:
        isotopes = spectrum["isotopes"]
        if spectrum["dimension"] == 1 and isotopes[0] in predicted:
            columns = [(isotopes[0], "ppm")]
        elif spectrum["dimension"] == 2 and sorted(isotopes) == ["13C", "1H"] and hc_kind(spectrum) != "HMBC":
            columns = [("1H", "ppm"), ("13C", "ppm2")]
        else:
            continue   # a COSY or HMBC cross-peak does not say which shift belongs to which atom
        for isotope, key in columns:
            for signal in session.predicted(candidate_id, spectrum["id"]):
                for atom in signal["atom_ids"]:
                    predicted[isotope].setdefault(atom, set()).add(signal[key])
            for assignment in session.assignments(spectrum["id"], candidate_id):
                if assignment["peak"].get(key) is None:
                    continue
                for atom in _atoms(assignment):
                    measured[isotope].setdefault(atom, set()).add(assignment["peak"][key])
                    by.setdefault(atom, set()).add(assignment["by"])
                    if assignment.get("stale"):
                        stale.add(atom)
    mol = Chem.MolFromMolBlock(molblock or "", removeHs=False)
    if mol is None:
        return []

    def text(values, isotope):
        return ", ".join(dict.fromkeys(f"{value:.2f}" if isotope == "1H" else f"{value:.1f}" for value in sorted(values, reverse=True)))

    grouped = {}
    for atom in sorted(set(predicted["1H"]) | set(predicted["13C"]) | set(measured["1H"]) | set(measured["13C"])):
        if atom >= mol.GetNumAtoms():
            continue
        row = (text(predicted["1H"].get(atom, ()), "1H"), text(measured["1H"].get(atom, ()), "1H"),
               text(predicted["13C"].get(atom, ()), "13C"), text(measured["13C"].get(atom, ()), "13C"),
               ", ".join(who for who in ("chemist", "app") if who in by.get(atom, ())), atom in stale)
        grouped.setdefault(row, []).append(atom)
    return [{"atoms": ", ".join(f"{mol.GetAtomWithIdx(atom).GetSymbol()}{atom + 1}" for atom in atoms), "indices": atoms,
             "h_predicted": row[0], "h_measured": row[1], "c_predicted": row[2], "c_measured": row[3], "by": row[4], "stale": row[5]}
            for row, atoms in grouped.items()]


def regions(row, spectra, most: int = REGIONS) -> list[dict]:
    """The places in the spectra that carry a compound's result, at most ``most``.

    ``{"experiment_id", "kind", "predicted", "peak", "state"}``: ``predicted`` and ``peak`` are positions in ppm
    (two numbers in a 2D map), either may be None; ``state`` is "seen", "near" or "missing" for a signal of the
    found / not-found rule, "fitted" for a signal the ¹H fit placed. They are read from the saved comparison.
    ``collect`` adds ``marks``: every predicted position of the compound in that spectrum.
    """
    from ...multispectral import hc_kind

    def of_kind(kind):
        for spectrum in spectra:
            if spectrum["dimension"] == 1 and spectrum["isotopes"] == [kind]:
                return spectrum["id"]
            if spectrum["dimension"] == 2 and (kind == "COSY" and spectrum["isotopes"] == ["1H", "1H"]
                                               or hc_kind(spectrum) == kind or (kind == "HSQC" and hc_kind(spectrum) == "HMQC")):
                return spectrum["id"]
        return None

    if not row:
        return []
    found, distinct = [], row.get("distinct")
    if distinct:
        given = {(item["kind"], tuple(item["position"])): item for item in distinct.get("assigned", [])}
        for state in ("seen", "near", "missing"):
            for item in distinct.get(state) or []:
                peak = given.get((item["kind"], tuple(item["position"])), {})
                experiment_id = peak.get("experiment_id") or of_kind(item["kind"])
                if experiment_id:
                    found.append({"experiment_id": experiment_id, "kind": item["kind"], "predicted": list(item["position"]),
                                  "peak": list(peak["peak"]) if state == "seen" and peak.get("peak") is not None else None, "state": state})
    else:
        fit = row.get("mixture_fit") or {}
        for signal in sorted(fit.get("signals") or [], key=lambda signal: -signal.get("area", 0.)):
            found.append({"experiment_id": fit["experiment_id"], "kind": "1H", "predicted": None,
                          "peak": [signal["observed_ppm"]], "state": "fitted"})
    return found[:most]


def marked(structures, rows, spectra) -> dict | None:
    """The ¹H spectrum with the compounds ticked in the structures, annotated in the printed report as they are
    in the viewer: ``{"experiment_id",
    "compounds": [{"name", "marker", "ppm": [...]}]}``, the peaks each was matched to; None without a ¹H spectrum or a
    ticked compound with a matched peak."""
    proton = next((spectrum["id"] for spectrum in spectra if spectrum["dimension"] == 1 and spectrum["isotopes"] == ["1H"]), None)
    if proton is None:
        return None
    compounds = []
    for item in structures:
        if not item.get("shown"):
            continue
        ppm = sorted({round(region["peak"][0], 3) for region in regions(rows.get(item["id"]), spectra, most=64)
                      if region["kind"] == "1H" and region["peak"] and region["experiment_id"] == proton})
        if ppm:
            compounds.append({"name": item["name"], "marker": item["marker"], "ppm": ppm})
    return {"experiment_id": proton, "compounds": compounds} if compounds else None


WHOLE = (520., 170.)      # the annotated ¹H spectrum of Full details, in points


def spectrum_png(spectrum, chosen) -> bytes | None:
    """The whole ¹H spectrum in grey with each ticked compound's marker over the peaks it was matched to, one row of
    markers per compound so that they do not cover each other (``marked``)."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPolygonF

    x, y = spectrum["axes"][0], spectrum["data"]
    if len(x) < 3:
        return None
    every = [ppm for compound in chosen["compounds"] for ppm in compound["ppm"]]
    low, high = min(-.2, min(every) - .3), max(10.5, max(every) + .3)
    keep = (x >= low) & (x <= high)
    x, y = x[keep], y[keep]
    if len(x) < 3:
        return None
    font = figure_font(7)
    metrics = QFontMetricsF(font)
    rows = len(chosen["compounds"])
    band = 9.   # points per row of markers over the trace
    plot = QRectF(4., 4. + rows * band, WHOLE[0] - 8., WHOLE[1] - 4. - rows * band - (2.5 + 1.5 + 2 * metrics.height() + 3))
    image = QImage(round(WHOLE[0] * DENSITY), round(WHOLE[1] * DENSITY), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(DENSITY, DENSITY)
    painter.setFont(font)
    grey = QColor(COLORS["grey_800"])

    def across(ppm):
        return plot.right() - (ppm - low) / (high - low) * plot.width()

    top = max(float(np.percentile(y, 99.9)), 1e-12)
    floor = min(float(y.min()), 0.) - .02 * top
    step = max(1, len(x) // 4000)   # a few thousand points: as fine as print shows
    heights = np.clip((y[::step] - floor) / (top * 1.05 - floor), 0., 1.)
    painter.setPen(QPen(grey, .5))
    painter.save()
    painter.setClipRect(plot)
    painter.drawPolyline(QPolygonF([QPointF(across(a), plot.bottom() - b * plot.height()) for a, b in zip(x[::step], heights)]))
    painter.restore()
    for place, compound in enumerate(chosen["compounds"]):
        level = 4. + place * band + band / 2
        line = marker(compound["marker"]).line
        for ppm in compound["ppm"]:
            painter.setPen(QPen(QColor(line), .4, Qt.PenStyle.DotLine))
            painter.drawLine(QLineF(across(ppm), level + 3., across(ppm), plot.bottom()))
            painter.save()
            painter.translate(QPointF(across(ppm), level))
            painter.scale(.5, .5)
            draw_marker(painter, QPointF(0, 0), compound["marker"], "", 14.)
            painter.restore()
    painter.setPen(QPen(grey, .6))
    painter.drawLine(QLineF(plot.bottomLeft(), plot.bottomRight()))
    labels = plot.bottom() + 2.5 + 1.5
    for ppm, text in _ticks(low, high, most=12):
        painter.drawLine(QLineF(across(ppm), plot.bottom(), across(ppm), plot.bottom() + 2.5))
        width = metrics.horizontalAdvance(text)
        painter.drawText(QPointF(across(ppm) - width / 2, labels + metrics.ascent()), text)
    name = "¹H (ppm)"
    painter.drawText(QPointF(plot.center().x() - metrics.horizontalAdvance(name) / 2, labels + metrics.height() + 1 + metrics.ascent()), name)
    painter.end()
    return _png(image)


def timepoint_amounts(timepoints, structures, amounts) -> dict:
    """The ratios in every timepoint: ``{"timepoints", "rows", "standard", "notes"}``.

    ``rows`` are ``{"name", "cells", "marker"}``, one cell of text per timepoint that has amounts. Empty when
    nothing is measured.
    """
    names = {item["id"]: item["name"] for item in timepoints}
    order = {item["id"]: item["order"] for item in timepoints}
    measured = sorted((tube for tube in (amounts or {}).get("tubes", []) if tube.get("measured")),
                      key=lambda tube: order.get(tube["sample_id"], len(order)))
    if not measured:
        return {"timepoints": [], "rows": [], "standard": "", "notes": []}
    by_tube = [{row["id"]: row for row in tube["measured"]["rows"]} for tube in measured]
    rows, flagged = [], False
    markers = {item["id"]: item["marker"] for item in structures if item.get("marker") is not None}
    for structure in structures:   # in the order given: the report hands them over in the order of its results
        cells = []
        for found in by_tube:
            row = found.get(structure["id"])
            cells.append("" if row is None else "no signal of its own" if row.get("amount") is None else
                         result_scheme.ratio_text(row) + (" *" if row.get("flagged") else ""))
            flagged = flagged or bool(row and row.get("flagged"))
        if any(cells):
            rows.append({"name": structure["name"] + (" (set to 1)" if structure["id"] == amounts.get("standard_id") else ""), "cells": cells,
                         "marker": markers.get(structure["id"])})
    standard = next((item["name"] for item in structures if item["id"] == amounts.get("standard_id")), "")
    notes = ["Ratios of ¹H integrals per hydrogen: the median over each compound's own signals, with their range. "
             + (f"{standard} = 1 in every timepoint." if standard else
                "No compound is set to 1, so each timepoint is scaled to a compound of its own (the intended product where "
                "it was found, else the largest compound found) and the timepoints cannot be compared.")
             + " Ratios are not yields."]
    if flagged:
        notes.append("* Its signals disagree by more than 15%, which usually means an overlap.")
    for tube in measured:
        name = names.get(tube["sample_id"], tube["name"])
        notes.append(f"{name}: " + (tube["quantitative"]["text"] if tube.get("quantitative") else
                                    "the relaxation delay of its spectrum is not recorded, so its integrals cannot be checked."))
        notes += [f"{name}, check: {text}" for text in tube.get("warnings", [])]
    return {"timepoints": [names.get(tube["sample_id"], tube["name"]) for tube in measured], "rows": rows,
            "standard": standard, "notes": notes}


def unexplained(store, screen, amounts, structures) -> list[dict]:
    """What the listed compounds leave unexplained, as ``{"where", "text"}``: ¹H signal, fragments, masses, ¹⁹F and ³¹P signals."""
    from ... import fluorine_evidence
    from ...ions import polarity_setting
    from ...lcms import combine
    from ...providers import load_settings

    found = []
    for tube in (amounts or {}).get("tubes", []):
        lost = {tuple(item["range_ppm"]): item for item in tube.get("lost", [])}
        for row in tube.get("unassigned") or []:
            if row["unassigned_hydrogens"] < .1:
                continue
            low, high = row["range_ppm"]
            gone = lost.get((low, high))
            found.append({"where": f"¹H, {tube['name']}", "text": (
                f"{low:g}–{high:g} ppm: {row['unassigned_hydrogens']:.1f} H of {row['total_hydrogens']:.1f} H of signal belongs to "
                "no listed compound, counted in hydrogens of the compound whose ratio is 1"
                + (f"; the starting timepoint held {gone['start_hydrogens']:.1f} H here" if gone else "") + ".")})
    fragments = (screen or {}).get("fragments") or {}
    held = fragments.get("by_fragment", {})
    for fragment in fragments.get("fragments", []):
        if not held.get(fragment["id"]):
            found.append({"where": "Fragment", "text": fragment["text"].rstrip(".") + ": no listed compound holds it."})
    settings = load_settings(store)
    if settings.get("observed_mz"):
        rows = {row["candidate_id"]: row for row in (screen or {}).get("results", [])}
        combined = combine([(item["id"], item["name"], item["smiles"]) for item in structures], rows, settings["observed_mz"],
                           settings.get("mz_tolerance_da", .3), settings.get("lcms_peaks", ()), polarity_setting(settings))
        for item in combined["unassigned"]:
            if item.get("zone") or not item.get("hand_on", True):
                continue
            when = f"{item['retention_time_min']:.2f} min" if item.get("retention_time_min") is not None else "typed mass"
            modes = item.get("polarity") or [None] * len(item["mz"])
            found.append({"where": "LC-MS", "text": f"{when}: " + ", ".join(
                f"m/z {mz:.1f}{mode or ''} (M ≈ {neutral:.1f})" for mz, mode, neutral in zip(item["mz"], modes, item["neutral_if_protonated"]))
                + " fits no listed compound."})
    for nucleus, setting in fluorine_evidence.NUCLEI.items():
        record = fluorine_evidence.current(store, screen, nucleus) if screen and any(
            nucleus in item.get("isotopes", []) for item in store.list("experiment")) else None
        for row in fluorine_evidence.signal_rows(record) if record else []:
            if row["state"] in ("unassigned", "analogue"):
                found.append({"where": setting["label"], "text": f"{row['ppm']:.1f} ppm, {row['share']:.0%} of the {setting['word']} seen: {row['label']}."})
    return found


# ---- pictures ----------------------------------------------------------------------------------------------------

def _size(data) -> tuple[float, float]:
    """The width and height in points of PNG bytes drawn at ``DENSITY`` pixels per point, read from their header."""
    wide, high = struct.unpack(">II", data[16:24])
    return wide / DENSITY, high / DENSITY


def _picture(data) -> str:
    """An ``<img>`` holding PNG bytes drawn at ``DENSITY`` pixels per point, at its own size: no picture is scaled."""
    wide, high = _size(data)
    return (f'<img src="data:image/png;base64,{base64.b64encode(data).decode()}" width="{wide:.0f}" height="{high:.0f}">')


def _font(pixels, bold=False) -> QFont:
    """The report's typeface at a height in points, its letters at their designed widths: hinted to whole pixels (the
    default), the widths of a 9-point face come out uneven once the page is drawn larger than life."""
    font = figure_font(pixels, bold)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


@lru_cache(maxsize=16)
def _metrics(pixels, bold=False) -> QFontMetricsF:
    return QFontMetricsF(_font(pixels, bold))


def _text_width(text, pixels, bold=False) -> float:
    """The width in points of one line of ``text`` as the document sets it."""
    return _metrics(pixels, bold).horizontalAdvance(text)


def structure_png(smiles="", molblock="", numbered=()) -> bytes:
    """A structure in black on a clear ground at the report's one bond length (``BOND``), cut to its ink, which
    stands on the picture's lower edge; ``numbered`` atoms carry their number (index + 1). Kept once drawn: a
    report is laid out again at every change, mostly with the same structures."""
    return _structure_png(smiles or "", molblock or "", tuple(numbered))


@lru_cache(maxsize=256)
def _structure_png(smiles, molblock, numbered) -> bytes:
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from ...adapters.structures import layout

    mol = Chem.MolFromMolBlock(molblock, removeHs=False) if molblock else None
    if mol is None:
        mol = Chem.MolFromSmiles(smiles)
    if not mol.GetNumConformers() or not mol.GetConformer().GetPositions().any():
        layout(mol)   # typed as SMILES, or stored without a drawing
    for index in numbered:
        if index < mol.GetNumAtoms():
            mol.GetAtomWithIdx(index).SetProp("atomNote", str(index + 1))
    mol = Chem.RemoveHs(mol)   # the drawing's hydrogens are implicit; heavy atoms keep their notes
    rdDepictor.StraightenDepiction(mol)
    # One scale for every drawing: the median bond 1.5 units long, whatever scale a chemist's drawing came in at.
    conformer = mol.GetConformer()
    positions = conformer.GetPositions()
    lengths = sorted(float(((positions[bond.GetBeginAtomIdx()] - positions[bond.GetEndAtomIdx()]) ** 2).sum() ** .5)
                     for bond in mol.GetBonds())
    if lengths and lengths[len(lengths) // 2] > 0:
        for index, place in enumerate(positions * (1.5 / lengths[len(lengths) // 2])):
            conformer.SetAtomPosition(index, place.tolist())

    def draw(width, height, padding):
        drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
        options = drawer.drawOptions()
        rdMolDraw2D.SetACS1996Mode(options, 1.5)   # double bonds 18 % of a bond apart, labels with the ACS margin
        options.useBWAtomPalette()
        options.clearBackground = False
        options.scalingFactor = options.fixedBondLength = BOND * DENSITY / 1.5   # pixels per unit
        options.bondLineWidth, options.fixedFontSize, options.padding = LINE * DENSITY, round(LABEL * DENSITY), padding
        options.annotationFontScale = NUMBER / LABEL
        options.setAtomNoteColour(tuple(int(COLORS["grey_600"][index:index + 2], 16) / 255 for index in (1, 3, 5)))
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return drawer

    # On a canvas RDKit sizes for itself it rounds the scale with the canvas (a bond came out 0.5 to 3 % short,
    # differently for each molecule); on a canvas of that size, given beforehand, it draws at the length asked for.
    sized = draw(-1, -1, .05)
    return _trimmed(draw(sized.Width(), sized.Height(), 0.).GetDrawingText())


def _trimmed(data) -> bytes:
    """A drawing cut to its ink, on a canvas a whole number of points wide and high (so ``_picture`` places it at
    exactly its own size), the ink on the lower edge: structures in one row then stand on one line."""
    image = QImage.fromData(data).convertToFormat(QImage.Format.Format_ARGB32)
    alpha = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())[:, 3:4 * image.width():4]
    rows, columns = np.flatnonzero(alpha.any(axis=1)), np.flatnonzero(alpha.any(axis=0))
    if not len(rows):
        return data
    wide, high = (DENSITY * math.ceil((last - first + 1) / DENSITY) for first, last in ((columns[0], columns[-1]), (rows[0], rows[-1])))
    left = int(columns[0]) - (wide - int(columns[-1] - columns[0] + 1)) // 2
    return _png(image.copy(left, int(rows[-1]) + 1 - high, wide, high))   # what lies outside the picture is clear


def arrow_png(width) -> bytes:
    """The reaction arrow of the scheme."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPolygonF

    image = QImage(int(width * DENSITY), 10 * DENSITY, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(DENSITY, DENSITY)
    painter.setPen(QPen(QColor(COLORS["grey_800"]), 1.))
    painter.setBrush(QColor(COLORS["grey_800"]))
    painter.drawLine(QPointF(1, 5), QPointF(width - 7, 5))
    painter.drawPolygon(QPolygonF([QPointF(width - 1, 5), QPointF(width - 9, 2), QPointF(width - 9, 8)]))
    painter.end()
    return _png(image)


def _png(image) -> bytes:
    from PySide6.QtCore import QBuffer

    buffer = QBuffer()
    buffer.open(QBuffer.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(buffer.data())


def marker_png(index, size=MARKER) -> bytes:
    """Compound ``index``'s marker (``theme.draw_marker``) as a picture, for beside its name."""
    from PySide6.QtCore import QPointF

    side = round(1.4 * size * DENSITY)
    image = QImage(side, side, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.scale(DENSITY, DENSITY)
    draw_marker(painter, QPointF(.7 * size, .7 * size), index, "", size)
    painter.end()
    return _png(image)


def region_png(spectrum, region) -> bytes | None:
    """One region of a spectrum: the measured trace or contours in grey, the compound's predicted positions as
    ticks (crosses on a map) in the compound's colour, and its marker on the peak given to it. None when the
    spectrum does not reach that place. Drawn with Qt in points, ``DENSITY`` pixels each, on a clear background."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPolygonF

    from .nmr_plot import prepare_contours

    record, axes, data = spectrum["experiment"], spectrum["axes"], spectrum["data"]
    centre, marks = region["peak"] or region["predicted"], region.get("marks", ())
    index = region.get("marker", 0)
    chosen = marker(index)
    isotopes = [axis.get("isotope") for axis in record["axes"]]
    order = [0, 1] if len(axes) == 1 or isotopes[0] == "1H" else [1, 0]   # a map is drawn with ¹H across, as its positions are given
    spans = [(centre[place] - HALF_WIDTH.get(isotopes[axis], .12), centre[place] + HALF_WIDTH.get(isotopes[axis], .12))
             for place, axis in enumerate(order[:len(axes)])]
    masks = [(axes[axis] >= low) & (axes[axis] <= high) for axis, (low, high) in zip(order, spans)]
    if any(mask.sum() < 3 for mask in masks):
        return None
    grey = QColor(COLORS["grey_800"])
    font = figure_font(7)
    metrics = QFontMetricsF(font)
    x_ticks = _ticks(*spans[0])
    y_ticks = _ticks(*spans[1]) if len(axes) == 2 else []
    # the plot's box in points: room below for the tick labels and the axis name; on a map, room left for both too
    left = 3. + (2.5 + 2 + max(metrics.horizontalAdvance(text) for _, text in y_ticks) + 2 + metrics.height() if y_ticks else 0.)
    plot = QRectF(left, 3., REGION[0] - left - 3., REGION[1] - 3. - (2.5 + 1.5 + 2 * metrics.height() + 1 + 2))
    image = QImage(round(REGION[0] * DENSITY), round(REGION[1] * DENSITY), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(DENSITY, DENSITY)
    painter.setFont(font)

    def across(ppm):   # ppm runs right to left, as on every NMR axis
        return plot.right() - (ppm - spans[0][0]) / (spans[0][1] - spans[0][0]) * plot.width()

    def line(points, colour, width, style=Qt.PenStyle.SolidLine):
        painter.setPen(QPen(QColor(colour), width, style, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))

    def place_marker(at, opacity=1.):   # theme.draw_marker at twice the size, halved: its edge as thin as print wants
        painter.save()
        painter.setOpacity(opacity)
        painter.translate(at)
        painter.scale(.5, .5)
        draw_marker(painter, QPointF(0, 0), index, "", 2 * (9. if len(axes) == 1 else 10.))
        painter.restore()

    painter.save()
    painter.setClipRect(plot)
    if len(axes) == 1:
        x, y = axes[0][masks[0]], data[masks[0]]
        top = max(float(y.max()), 1e-12)
        low, high = min(float(y.min()), 0.) - .04 * top, 1.3 * top

        def up(fraction):
            return plot.bottom() - fraction * plot.height()

        line(zip(across(x), up((y - low) / (high - low))), grey, .7)
        for ppm in marks:
            line([(across(ppm[0]), up(.88)), (across(ppm[0]), up(.98))], chosen.line, 1.4)
        painter.restore()
        if region["peak"]:
            place_marker(QPointF(across(region["peak"][0]), up(.77)))
        painter.setPen(QPen(grey, .6))
        painter.drawLine(QLineF(plot.bottomLeft(), plot.bottomRight()))
    else:
        def down(ppm):   # the other axis rises downwards, as ¹³C does on a printed map
            return plot.top() + (ppm - spans[1][0]) / (spans[1][1] - spans[1][0]) * plot.height()

        z = data[np.ix_(masks[1], masks[0])] if order == [0, 1] else data[np.ix_(masks[0], masks[1])].T
        x, y = axes[order[0]][masks[0]], axes[order[1]][masks[1]]
        floor = max(8 * 1.4826 * float(np.median(np.abs(data))), .02 * float(np.abs(z).max()), 1e-12)
        if float(np.abs(z).max()) > floor:
            for sign, colour, style in ((1, COLORS["grey_800"], Qt.PenStyle.SolidLine), (-1, COLORS["grey_400"], Qt.PenStyle.DashLine)):
                points = prepare_contours(x, y, z, floor)[sign]   # the viewer's levels, each a factor of 1.8 above the last
                for piece in np.split(points, np.flatnonzero(np.isnan(points[:, 0]))):
                    piece = piece[~np.isnan(piece[:, 0])]
                    if len(piece) > 1:
                        line(zip(across(piece[:, 0]), down(piece[:, 1])), colour, .5, style)   # negative dashed: apart in black and white
        for ppm in marks:
            at = QPointF(across(ppm[0]), down(ppm[1]))
            line([(at.x() - 3.5, at.y()), (at.x() + 3.5, at.y())], chosen.line, 1.4)
            line([(at.x(), at.y() - 3.5), (at.x(), at.y() + 3.5)], chosen.line, 1.4)
        painter.restore()
        if region["peak"]:
            place_marker(QPointF(across(region["peak"][0]), down(region["peak"][1])), .85)
        painter.setPen(QPen(grey, .6))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(plot)
        name = _nucleus(isotopes[order[1]]) + " (ppm)"
        for ppm, text in y_ticks:
            painter.drawLine(QLineF(plot.left() - 2.5, down(ppm), plot.left(), down(ppm)))
            painter.drawText(QRectF(0, down(ppm) - metrics.height() / 2, plot.left() - 4.5, metrics.height()),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
        painter.save()
        painter.translate(3. + metrics.ascent(), plot.center().y())
        painter.rotate(-90)
        painter.drawText(QPointF(-metrics.horizontalAdvance(name) / 2, 0), name)
        painter.restore()
    labels = plot.bottom() + 2.5 + 1.5
    for ppm, text in x_ticks:
        painter.drawLine(QLineF(across(ppm), plot.bottom(), across(ppm), plot.bottom() + 2.5))
        width = metrics.horizontalAdvance(text)
        if width / 2 <= across(ppm) <= REGION[0] - width / 2:   # a label that would be cut at the edge is left out
            painter.drawText(QPointF(across(ppm) - width / 2, labels + metrics.ascent()), text)
    name = _nucleus(isotopes[order[0]]) + " (ppm)"
    painter.drawText(QPointF(plot.center().x() - metrics.horizontalAdvance(name) / 2, labels + metrics.height() + 1 + metrics.ascent()), name)
    painter.end()
    return _png(image)


def _ticks(low, high, most=4) -> list[tuple[float, str]]:
    """Round positions for an axis from ``low`` to ``high``: at most ``most`` steps of 1, 2, 2.5 or 5 times a power of
    ten, each with its label at the step's decimals."""
    least = (high - low) / most
    power = int(np.floor(np.log10(least)))
    factor = next(factor for factor in (1, 2, 2.5, 5, 10) if factor * 10. ** power >= least * (1 - 1e-9))
    if factor == 10:
        factor, power = 1, power + 1
    step = factor * 10. ** power
    decimals = max(0, (1 if factor == 2.5 else 0) - power)
    first = np.ceil(low / step - 1e-9) * step
    places = first + step * np.arange(int(np.floor((high - first) / step + 1e-9)) + 1)
    return [(float(place), f"{round(place, decimals) + 0.:.{decimals}f}") for place in places]   # + 0. turns -0.0 into 0.0


def _nucleus(isotope):
    return {"1H": "¹H", "13C": "¹³C", "19F": "¹⁹F", "31P": "³¹P"}.get(isotope, isotope or "")


def _place(kind, position):
    kind = _nucleus(kind) if kind in ("1H", "13C") else kind
    return f"{kind} " + " / ".join(f"{value:.2f}" if index == 0 and kind != "¹³C" or kind == "COSY" else f"{value:.1f}"
                                   for index, value in enumerate(position)) + " ppm"


# Whose an assignment is, in the structure bank's words (its card says "you" where a printed page says "the chemist").
# No colour: colour belongs to the compound.
# What the consultation may say of a structure it suggested: the structure bank's labels, and the keys of ``consult.said``.
SAID = (("Would explain", "explains"), ("Could form by", "forms_by"), ("To confirm", "confirm_by"), ("LC-MS peaks", "lc_text"))
ASSIGNED_BY = {"chemist": "assigned by the chemist", "app": "matched by the app", "chemist, app": "assigned by the chemist", "": "not assigned"}
EVIDENCE_KINDS = {"NMR": "NMR pattern", "1H fit": "¹H fit", "19F": "¹⁹F", "31P": "³¹P", "fragments": "Fragments"}
REGION_WORDS = {"seen": "seen", "near": "a peak near, not close enough to count", "missing": "no peak", "fitted": "placed by the ¹H fit"}


# ---- pages -------------------------------------------------------------------------------------------------------

def page_layout(landscape=True) -> QPageLayout:
    """Letter where inches are used, A4 elsewhere; landscape, so that the first page reads as a slide."""
    size = QPageSize.PageSizeId.Letter if QLocale().measurementSystem() != QLocale.MeasurementSystem.MetricSystem else QPageSize.PageSizeId.A4
    return QPageLayout(QPageSize(size), QPageLayout.Orientation.Landscape if landscape else QPageLayout.Orientation.Portrait,
                       QMarginsF(MARGIN_IN, MARGIN_IN, MARGIN_IN, MARGIN_IN), QPageLayout.Unit.Inch)


PILL = "pill"   # the title of a span that ``_draw_page`` paints a pill behind, before its colours


def _badge(word) -> str:
    """A result word as a pill in its colours (``theme.RESULT_COLORS``, the window's badges). Qt's text document
    draws no rounded corner, so the span only names the pill's fill and outline in its title; ``_draw_page`` paints
    the pill behind the word where ``_marks`` finds it laid out, and the word stays text in the PDF. The word is
    smaller than the text around it; the character without width after it is of that text's size, so that a word
    alone in a cell of a table stands on the line of its row's other cells and not higher."""
    if not word:
        return ""
    fill, ink, outline = RESULT_COLORS[word]
    return (f'<span title="{PILL} {fill} {outline}" style="font-size:8px; color:{ink};">&nbsp;&nbsp;'
            f'{escape(word).replace(" ", "&nbsp;")}&nbsp;&nbsp;</span>&#8204;')


def _badge_width(word) -> float:
    return _text_width(f"\xa0\xa0{word}\xa0\xa0", 8) if word else 0.


# Sizes are whole pixels (one pixel is one point on the page): the text document rounds a fraction. A heading is
# given no size: the text document sets it, and all text inside it, at a multiple of the body's size whatever a
# style says (h1 twice, h2 one and a half times, h3 1.2 times: 18, 14 and 11 points).
STYLE = f"""
body {{ font-family: Arial; font-size: 9px; color: {COLORS['grey_800']}; }}
h1 {{ color: {COLORS['grey_1000']}; margin: 0 0 4px 0; }}
h2 {{ color: {COLORS['grey_1000']}; margin: 0 0 8px 0; }}
h3 {{ color: {COLORS['grey_1000']}; margin: 12px 0 4px 0; }}
p {{ margin: 0 0 4px 0; }}
.lead {{ font-size: 11px; }}
.small {{ font-size: 8px; color: {COLORS['grey_600']}; }}
.name {{ font-size: 9px; font-weight: bold; color: {COLORS['grey_1000']}; }}
th {{ font-size: 7px; font-weight: normal; letter-spacing: 0.5px; color: {COLORS['grey_600']}; text-align: left; border-bottom: 0.5px solid {COLORS['grey_400']}; padding: 3px 10px 3px 0; }}
th.number {{ text-align: right; }}
td.cell {{ padding: 4px 10px 3px 0; }}
td.number {{ padding: 4px 10px 3px 0; text-align: right; }}
"""


RULE, RULE_LEVEL = "rule", 6   # the title of the span of a rule, and the level of the heading it is written as
LEAD = 1                       # the user state of a paragraph that, like a heading, stays on the page of what follows it


def _rule(above=8, below=8) -> str:
    """A hairline across the page between two parts of it, in the middle of an empty line of text with ``above``
    and ``below`` points around it. The text document draws ``<hr>`` thick and dark, so ``_draw_page`` paints the
    rule; it is written as a heading because, like one, it belongs to what follows it (``_keep_together``), and it
    is not drawn where it would begin a page."""
    return f'<h{RULE_LEVEL} style="margin: {above}px 0 {below}px 0;"><span title="{RULE}">&nbsp;&nbsp;</span></h{RULE_LEVEL}>'


def _said(item) -> str:
    """What the consultation said of a structure it suggested, as quiet lines under the origin: what it would explain,
    how it could form, what would confirm it. No heading: the origin word says whose they are."""
    said = item.get("said") or {}
    return "".join(f'<br><span class="small">{label}: {escape(said[key])}</span>' for label, key in SAID if said.get(key))


def _marker(item, after="") -> str:
    """The compound's marker as a picture, then ``after``; nothing for a compound that has none."""
    if item.get("marker") is None:
        return ""
    return _picture(marker_png(item["marker"])).replace("<img ", '<img style="vertical-align:middle;" ') + after


def _mark(item) -> str:
    """The compound's marker, to stand before its name in a line of text."""
    return _marker(item, "&nbsp;")


def _source(item, tag="br") -> str:
    """Whose word a compound's badge shows and the other word (``consult.source_note``), small, under the badge."""
    note = item.get("source_note")
    if not note:
        return ""
    return (f'<br><span class="small">{escape(note)}</span>' if tag == "br" else f'<p class="small">{escape(note)}</p>')


def _caption(item) -> str:
    """What stands under the name of a structure that is not in the scheme: its result word and ratio, then who
    proposed it, the one sentence that decided the word and what the consultation said of it."""
    lines = [_badge(item["word"])] if item.get("word") else []
    if item.get("source_note"):
        lines.append(f'<span class="small">{escape(item["source_note"])}</span>')
    if item.get("ratio"):
        lines.append(escape(item["ratio"]))
    for key in ("origin", "reason"):
        if item.get(key):
            lines.append(f'<span class="small">{escape(item[key])}</span>')
    return "<br>".join(lines) + _said(item)


# ---- rows of structures --------------------------------------------------------------------------------------------

EMPTY = "<td></td>"
WORD_SLACK = 6.   # extra points over Qt's horizontalAdvance so QTextDocument never breaks a word mid-syllable


def breakable_name(name: str, pixels: int = 9, bold: bool = True) -> str:
    """Insert zero-width break opportunities after chemical punctuation only inside single tokens wider than ``NAME``,
    so long IUPAC names wrap at hyphens or brackets instead of mid-syllable while ordinary names stay untouched."""
    out = []
    for token in name.split(" "):
        if _text_width(token, pixels, bold) > NAME:
            token = re.sub(r"([-,)\]/])(?=\S)", "\\1\u200b", token)
        out.append(token)
    return " ".join(out)


def _cell_width(item, name, under=0., pixels=9, bold=True) -> float:
    """How wide a structure's cell is in a row of structures, in points: as wide as its drawing, as its name
    (``pixels`` high; it wraps at ``NAME``, never inside a word) or as what stands ``under`` it, whichever is widest,
    and the gap to the next cell."""
    segments = [seg for word in breakable_name(name, pixels, bold).split() for seg in word.split("\u200b") if seg]
    longest = max((_text_width(seg, pixels, bold) for seg in segments), default=0.)
    return math.ceil(max(_size(structure_png(item["smiles"]))[0], min(_text_width(name, pixels, bold), NAME),
                         longest + WORD_SLACK, under) + GAP) + 1.


def _structure_cell(item, wide, name, under="", align="center") -> tuple[str, str, str]:
    """A structure's three cells in a row of structures, top to bottom: its drawing, standing on the row's line; its
    marker over ``name``; and ``under`` (a result word, a ratio, sentences)."""
    cell = f'<td width="{wide:.0f}" align="{align}"'
    edge = f"{GAP / 2:.0f}px" if align == "center" else f"{GAP:.0f}px"
    left = edge if align == "center" else "0"
    return (f'{cell} valign="bottom" style="padding: 0 {edge} 4px {left};">{_picture(structure_png(item["smiles"]))}</td>',
            f'{cell} valign="top" style="padding: 0 {edge} 0 {left};">{_marker(item, "<br>")}{name}</td>',
            f'{cell} valign="top" style="padding: 3px {edge} 0 {left};">{under}</td>' if under else EMPTY)


def _band(columns, above=0.) -> str:
    """One row of structures as a table: ``columns`` are its cells from left to right, each a tuple of ``<td>``s from
    top to bottom (``_structure_cell``), so the drawings share a line, the names the next and the words a third. A
    line on which every cell is empty is left out."""
    lines = [line for line in zip(*columns) if any(cell != EMPTY for cell in line)]
    return (f'<table cellspacing="0" cellpadding="0" style="margin-top:{above:.0f}px;">'
            + "".join("<tr>" + "".join(line) + "</tr>" for line in lines) + "</table>")


def structure_grid(widths, width, start=0.) -> tuple[float, float, list[list[tuple[int, int]]]]:
    """How cells ``widths`` points wide fill a place ``width`` points wide whose first row begins at ``start`` (where
    the scheme's arrow ends): ``(column, indent, rows)``, each row its cells as ``(place, columns it takes)``.

    Everything stands in one row, each cell at its own width, when that fits; ``column`` is then 0. Otherwise the
    cells go into a grid of equal columns ``column`` points wide, as wide as the usual structure needs: a wider one
    takes as many columns as it needs (a row to itself when it needs more than a row has), so none is ever drawn
    smaller. The rows after the first begin ``indent`` points in: under the first row's first cell when that costs
    no more rows; else as far left as whole columns reach, so that the columns of all rows still line up; else at
    the left edge, which fills a narrow place (never two in a row beside empty space) and gives the widest structure
    the whole width. The first row is empty when nothing fits after ``start``.
    """
    if not widths or start + sum(widths) <= width:
        return 0., start, [[(place, 1) for place in range(len(widths))]]
    usual = sorted(widths)[len(widths) // 2]
    column = max(wide for wide in widths if wide <= 1.5 * usual)

    def rows(indent):
        first, later = int((width - start) // column), max(int((width - indent) // column), 1)
        found, room = [[]], first
        for place, wide in enumerate(widths):
            span = min(max(1, math.ceil(wide / column - 1e-6)), later)
            if span > room and (found[-1] or len(found) == 1):
                found.append([])
                room = later
            found[-1].append((place, span))
            room -= span
        return found

    indents = ([start] if column <= width - start else []) + [start - int(start // column) * column, 0.]
    indent = min((indent for indent in indents if max(widths) <= width - indent or not indent), key=lambda indent: len(rows(indent)))
    return column, indent, rows(indent)


def _rise(items) -> float:
    """How far over the line the structures stand on the arrow and the plus signs of their row are drawn, in points:
    half the usual height of the row's drawings, within one and a half to three bonds."""
    heights = sorted(_size(structure_png(item["smiles"]))[1] for item in items)
    return min(max(heights[len(heights) // 2] / 2 if heights else 0., 1.5 * BOND), 3 * BOND)


def _scheme_html(scheme, width) -> str:
    """The scheme: the reactants, the arrow under its conditions, then the compounds, every structure at its own size
    on the line of its row, with its marker and name under it, then its result word and ratio (a reactant's ratio at
    the start). What does not fit one line wraps and nothing is drawn smaller: the reactants go on to further lines
    before the arrow, the compounds into the rows ``structure_grid`` gives."""
    left, right = scheme["left"], scheme["right"]
    over, under = scheme["conditions"]
    arrow = math.ceil(min(max(ARROW, _text_width(over, 8) + 20, _text_width(under, 8) + 20), WIDEST_ARROW))
    lefts = [_cell_width(item, item["caption"][0], min(_text_width(item["ratio"], 8), NAME)) for item in left]
    amounts = [f'{item["amount"]:.2f}' if item.get("amount") is not None else "" for item in right]
    rights = [_cell_width(item, item["caption"][0], _badge_width(item["word"]) + (_text_width(" " + amount, 8) if amount else 0.))
              for item, amount in zip(right, amounts)]
    lines, used = [[]], 0.   # the reactants in lines, a plus before every one but the first; the arrow ends the last line
    for place, wide in enumerate(lefts):
        need = wide + (PLUS if place else 0.)
        if lines[-1] and used + need + (arrow if place == len(lefts) - 1 else 0.) > width:
            lines.append([])
            used = 0.
        lines[-1].append(place)
        used += need
    column, indent, rows = structure_grid(rights, width, used + arrow)

    def name(item):
        return f'<span class="name">{escape(breakable_name(item["caption"][0], 9, True))}</span>'

    def compounds(row):
        return [_structure_cell(right[place], max(column * span, rights[place]), name(right[place]),
                                _badge(right[place]["word"]) + (f'<span style="font-size:8px;">&nbsp;{amounts[place]}</span>' if amounts[place] else ""))
                for place, span in row]

    bands = []
    for number, line in enumerate(lines):
        last = number == len(lines) - 1
        rise = _rise([left[place] for place in line] + ([right[place] for place, _ in rows[0]] if last else []))
        columns = []
        for place in line:
            if place:
                columns.append((f'<td width="{PLUS:.0f}" align="center" valign="bottom" style="padding-bottom:{rise - 7:.0f}px; font-size:13px;">+</td>',
                                EMPTY, EMPTY))
            item = left[place]
            columns.append(_structure_cell(item, lefts[place], name(item), f'<span class="small">{escape(item["ratio"])}</span>' if item["ratio"] else ""))
        if last:   # the arrow's line is ``rise`` over the structures' line: under it stand one line of conditions and half the arrow's picture
            columns.append((f'<td width="{arrow:.0f}" align="center" valign="bottom" style="padding: 0 8px {max(rise - 14, 0):.0f}px 8px;">'
                            f'<span class="small">{escape(over)}</span><br>{_picture(arrow_png(arrow - 16))}<br>'
                            f'<span class="small">{escape(under) or "&nbsp;"}</span></td>', EMPTY, EMPTY))
            columns += compounds(rows[0])
        bands.append(_band(columns, above=16 if number else 0))
    for row in rows[1:]:
        bands.append(_band(([(f'<td width="{indent:.0f}"></td>',) * 3] if indent >= 1 else []) + compounds(row), above=16))
    return "".join(bands)


def _results_html(items, width) -> str:
    """What the spectra say of each compound of the scheme, as the table under it: its result word (and whose word it
    is), the one sentence that decided the word, and its ratio or why it has none. Nothing before an analysis. The
    names' column is as wide as the longest name, up to a third of the ``width`` points; the sentence gets the room
    the other columns leave."""
    if not any(item["word"] for item in items):
        return ""
    ratios = any(item["ratio"] for item in items)
    sourced = any(item.get("source_note") for item in items)
    rows = [[f'<span class="name">{escape(item["caption"][0])}</span>', _badge(item["word"]) + _source(item), escape(item["reason"])]
            + ([escape(item["ratio"].removeprefix("ratio "))] if ratios else []) for item in items]
    name = round(min(100 * (max(_text_width(item["caption"][0], 9, True) for item in items) + 12) / width + GUTTER, 34), 1)
    result, ratio = 26 if sourced else 10, 20 if ratios else 0
    return ('<div style="margin-top:14px;">' + _table(["Compound", "Result", "Key evidence"] + (["Ratio (range)"] if ratios else []), rows,
                                                    widths=(name, result, 100 - name - result - ratio, ratio), marks=[_marker(item) for item in items])
            + "</div>")


def _lookalikes_html(look, drawn, width) -> tuple[set, str]:
    """The compounds of the scheme (``drawn``, its items after the arrow) that the spectra cannot tell apart, one block
    per set of signals they share, and the consultation's proposals nothing speaks for as one line of names
    ("Group the look-alikes"): ``(their ids, the HTML)``. Only a set of which two or more are drawn is a
    block; a single one keeps its place in the scheme. The members are drawn as in the scheme, at the same bond
    length, in rows that wrap."""
    drawn = {item["id"]: item for item in drawn}
    folded, html = set(), []
    for group in look.get("groups", []):
        members = [drawn[identifier] for identifier in group["ids"] if identifier in drawn]
        if len(members) < 2:
            continue
        folded.update(item["id"] for item in members)
        also = [name for identifier, name in group["names"].items() if identifier not in drawn]
        widths = [_cell_width(item, item["name"], pixels=8, bold=False) for item in members]
        column, indent, rows = structure_grid(widths, width)
        # a lead: the page is not cut between it and its first row of structures (``_keep_together``)
        html.append(f'<p style="-qt-user-state:{LEAD}; margin-top:14px;">{_badge(group.get("word") or result_text.WORDS["apart"])}'
                    f'&nbsp; <span class="name">{escape(lookalikes.headline(group["shared"], len(members), also))}</span>'
                    + (f'<br><span class="small">{escape(group["split"])}</span>' if group["split"] else "") + "</p>"
                    + "".join(_band([_structure_cell(members[place], max(column * span, widths[place]),
                                                     f'<span class="small">{escape(breakable_name(members[place]["name"], 8, False))}</span>') for place, span in row],
                                    above=6) for row in rows))
    idle = [drawn[identifier] for identifier in look.get("no_evidence", []) if identifier in drawn]
    if idle:
        folded.update(item["id"] for item in idle)
        html.append(f'<p class="small" style="margin-top:14px;"><b>Considered, no evidence ({len(idle)}):</b> '
                    + escape(", ".join(item["name"] for item in idle))
                    + ". Proposed by the consultation; none has a signal of its own here, and no observed mass fits them.</p>")
    return folded, "".join(html)


GUTTER = 2.4   # per cent of the page a table's column of markers takes


def _table(headers, rows, numeric=(), widths=(), marks=None) -> str:
    """A table with one light rule, under its headings, and none between its rows; ``numeric`` columns are
    right-aligned, ``widths`` are per cent of the page. ``marks`` gives each row's compound marker (``_marker``),
    which stands in a narrow column of its own before the first: a name that wraps stays clear of it."""
    def width(index):
        share = widths[index] - (GUTTER if marks is not None and index == 0 else 0.) if index < len(widths) and widths[index] else 0.
        return f' width="{share:g}%"' if share else ""
    right = ' class="number" align="right"'
    head = "".join(f'<th{width(index)}{right if index in numeric else ""}>{escape(text).upper()}</th>' for index, text in enumerate(headers))
    body = "".join("<tr>" + (f'<td style="padding: 2px 0 0 0;">{marks[place]}</td>' if marks is not None else "")
                   + "".join(f'<td class="{"number" if index in numeric else "cell"}">{text}</td>' for index, text in enumerate(row)) + "</tr>"
                   for place, row in enumerate(rows))
    gutter = f'<th width="{GUTTER:g}%"></th>' if marks is not None else ""
    # the headings are a ``<thead>``: the layout repeats them on every page the table runs on to
    return f'<table cellspacing="0" cellpadding="0" width="100%" style="margin-bottom:6px;"><thead><tr>{gutter}{head}</tr></thead>{body}</table>'


def _story_html(story) -> str:
    """What happened in this reaction: its cautions in red first, then one paragraph per sentence, the headline bold."""
    cautions = [item["text"] for item in story if item.get("kind") == "caution"]
    rest = [item for item in story if item.get("kind") != "caution"]
    return ("<h3>What happened in this reaction</h3>"
            + "".join(f'<p style="color:{COLORS["red_dark"]};">{escape(text)}</p>' for text in cautions)
            + "".join(f'<p><b>{escape(item["text"])}</b></p>' if item.get("kind") == "headline" else f'<p>{escape(item["text"])}</p>'
                      for item in rest))


def _notes(lines) -> str:
    return "".join(f'<p class="small">{escape(line)}</p>' for line in lines)


def html(report, spectrum=None, width=720.) -> str:
    """The report as the HTML Qt's text document lays out, ``width`` points wide. ``spectrum(experiment_id)`` is the
    session's read of a spectrum, used to draw the regions; it is the only thing read here, so this may run on a
    worker thread."""
    scheme, compounds = report["scheme"], report["compounds"]
    pages = []
    # 1. the scheme: a page that reads on its own
    first = [f'<h1>{escape(report["title"])}</h1>',
             f'<p class="lead">{escape(scheme["headline"] or "Not compared with a spectrum yet")}</p>']
    flask = report.get("flask")
    if flask and flask.get("scheme_check"):   # the tube does not match its scheme: said before anything else
        first.append(f'<p class="lead" style="color:{COLORS["red_dark"]};">{escape(flask["scheme_check"])}</p>')
    first.append('<p class="small">' + escape(" · ".join(filter(None, [report["ranked"], ", ".join(report["spectra"]), report["date"]]))))
    if flask and not report["full"]:   # the short report stays one page: the flask on the line under the headline,
        first[-1] += f' · <b>In the flask:</b> {escape(composition.summary_line(flask, counts=False))}'   # which counts the compounds
    first[-1] += "</p>"
    if report["full"] and report.get("story"):   # Full details leads with what happened, then the flask's table
        first.append(_story_html(report["story"]))
    if flask and report["full"]:
        first.append(_flask_html(flask, True))
    first.append(_rule(6, 14))
    if scheme["left"] or scheme["right"]:
        folded, blocks = _lookalikes_html(report.get("lookalikes") or {}, scheme["right"], width)
        drawn = [item for item in scheme["right"] if item["id"] not in folded]
        first += [_scheme_html(dict(scheme, right=drawn), width), _results_html(drawn, width), blocks]
    else:
        first.append("<p>No structure yet: add the reaction scheme or draw a compound.</p>")
    first.append(_rule(12, 8))
    # the share of the 1H signal no compound explains, per range; on the short report the flask's line gives it in one
    # number (the page stays one page), Full details keeps the ranges
    unexplained = [" ".join(scheme["unexplained"])] if scheme["unexplained"] and (report["full"] or not flask) else []
    explained = report.get("explained") or []
    count = report.get("explained_count", len(explained))
    first.append(_notes(([STALE] if report.get("stale") else []) + unexplained + scheme["notes"]
                        + ([report["consulted"]] if report.get("consulted") else [])
                        + ([f"The consultation was asked about {count} distinctive signal{'' if count == 1 else 's'} "
                            "no listed compound explained; Full details gives what each was taken for."] if explained and not report["full"] else [])
                        + (["A full analysis of this experiment is on record; Full details prints it."]
                           if report.get("detailed") and not report["full"] else [])))
    amounts = report["timepoints"]
    if not report["full"]:   # the short report: the scheme, and the ratios across timepoints when there are several
        if len(amounts["timepoints"]) > 1:
            first += [_rule(10, 12), _amounts_html(amounts)]
        return _page(["".join(first)])
    chosen = report.get("marked")
    picture = spectrum_png(spectrum(chosen["experiment_id"]), chosen) if chosen and spectrum else None
    if picture:   # the compounds ticked in the structures, on the whole ¹H spectrum
        key = " &nbsp; ".join(f'{_mark(compound)}{escape(compound["name"])}' for compound in chosen["compounds"])
        first.append(f'<h3>The ticked compounds on the ¹H spectrum</h3>{_picture(picture)}<p class="small">{key}</p>')
    pages.append("".join(first))
    if report.get("detailed"):   # the model's reading, on pages of its own before the app's results
        pages.append(detailed_html(report["detailed"]))
    # 2. the results as a table, with the counts behind each word
    if report["analyzed"] and compounds:
        rows = [[f'<span class="name">{escape(item["name"])}</span>' + (" (intended product)" if item["intended"] else ""),
                 _badge(item["word"]) + _source(item), escape(item["ratio"].removeprefix("ratio ")), escape(item["counts"]),
                 escape(item["reason"]) + (f'<br><span class="small">{escape((item.get("table") or {}).get("sentence", ""))}</span>'
                                           if (item.get("table") or {}).get("sentence") else "")
                 + "".join(f'<br><span class="small">{escape(line)}</span>' for line in item.get("alternatives", [])),
                 escape(item["origin"])] for item in compounds]
        pages.append("<h2>Results</h2>" + _table(["Compound", "Result", "Ratio (range)", "What it rests on", "Why", "Proposed"],
                                                 rows, widths=(19, 15, 11, 21, 23, 11), marks=[_marker(item) for item in compounds])
                     + _notes(["The result words rest on counts of predicted signals that have a measured peak and, where there is "
                               "only a ¹H spectrum, on a fit of all listed compounds to it. A share of the fitted mixture is the "
                               "compound's part of what that fit puts on the spectrum, with its range over the fits that explain the "
                               "spectrum almost as well; it is not a yield. The app has no calibrated probability, so no percentage "
                               "of confidence is given."]))
    # 3. one page per compound the spectra speak for
    for item in compounds:
        if not item["own_page"]:
            continue
        numbered = structure_png(item["smiles"], item["molblock"], [index for row in item["shifts"] for index in row["indices"]])
        beside = _size(numbered)[0] <= .38 * width - 14   # a structure wider than the left column stands over both columns
        left = ([_picture(numbered)] if beside else []) + [
            f'<p style="margin-top:8px;">{_badge(item["word"])}&nbsp; {escape(item["ratio"])}</p>' + _source(item, "p"),
            f'<p>{escape(item["reason"])}</p>']
        for line in (item["counts"], item["assigned"], *item.get("alternatives", [])):
            if line:
                left.append(f'<p class="small">{escape(line)}</p>')
        if item["origin"]:
            note = item["note"] if not _said(item) else ""   # the consultation's own lines say what it would explain
            left.append(f'<p class="small">Proposed: {escape(item["origin"])}' + (f'. {escape(note)}' if note else "") + f"{_said(item)}</p>")
        right = []
        if item["shifts"]:
            nuclei = [(key, name) for key, name in (("h", "¹H"), ("c", "¹³C"))
                      if any(row[key + "_predicted"] or row[key + "_measured"] for row in item["shifts"])]
            rows = [[escape(row["atoms"])] + [row[key + column] or "–" for key, _ in nuclei for column in ("_predicted", "_measured")]
                    + [ASSIGNED_BY[row["by"]] + (" (check: the spectrum has changed)" if row["stale"] else "")]
                    for row in item["shifts"]]
            right.append(_table(["Atom"] + [f"{name} {column}" for _, name in nuclei for column in ("predicted", "measured")] + ["Assignment"],
                                rows, numeric=tuple(range(1, 2 * len(nuclei) + 1))))
            right.append(_notes(["Shifts in ppm. Atom numbers are those on the drawing. A hydrogen is listed under the atom that bears it."]))
        else:
            right.append('<p class="small">No predicted shifts for the spectra of this timepoint.</p>')
        table = item.get("table") or {}
        if table.get("by"):   # what each technique says of it (evidence.table), the sentence first
            right.append("<h3>By technique</h3>" + _table(["Technique", "Says", "What"],
                                                          [[escape(line["technique"]), escape(line["says"]), escape(line["detail"])] for line in table["by"]],
                                                          widths=(14, 14, 72)))
        lc = item.get("lc_share")
        evidence = item["evidence"] + ([{"kind": "LC-MS area", "text": (
            f'{100 * lc["share"]:.1f}% of the {lc["trace"]} peak area, as integrated in the LC-MS viewer'
            + (" (integration edited by you)." if lc["edited"] else "."))}] if lc else [])
        if evidence:
            right.append("<h3>Evidence</h3>" + "".join(f'<p><b>{escape(EVIDENCE_KINDS.get(entry["kind"], entry["kind"]))}.</b> {escape(entry["text"])}</p>'
                                                    for entry in evidence))
        page = [f'<h2>{_mark(item)}{escape(item["name"])}{" (intended product)" if item["intended"] else ""}</h2>',
                "" if beside else f"<p>{_picture(numbered)}</p>",
                # the room over the table is the drawing's: a heading's own margin does not count before a table
                f'<table cellspacing="0" cellpadding="0" width="100%" style="margin-top:6px;"><tr><td width="38%" valign="top" style="padding-right:14px;">'
                f'{"".join(left)}</td>'
                f'<td width="62%" valign="top">{"".join(right)}</td></tr></table>']
        drawn = []
        for region in item["regions"] if spectrum else []:
            picture = region_png(spectrum(region["experiment_id"]), region)
            if picture:
                drawn.append(f'<td valign="top" style="padding-right:10px;">{_picture(picture)}<br><span class="small">'
                             f'{escape(_place(region["kind"], region["peak"] or region["predicted"]))}: {REGION_WORDS[region["state"]]}</span></td>')
        if drawn:
            page.append('<h3>Where the spectra show it</h3><table cellspacing="0" cellpadding="0"><tr>' + "".join(drawn) + "</tr></table>"
                        + _notes(["Gray: the measured spectrum. Colored ticks or crosses: this compound's predicted positions. "
                                  "Its marker: the peak given to it."]))
        pages.append("".join(page))
    # 4. the compounds the spectra do not show
    rest = [item for item in compounds if not item["own_page"] and report["analyzed"]]
    if rest:   # a grid: each structure at its own size over what is said of it
        widths = [math.ceil(max(_size(structure_png(item["smiles"]))[0], TEXT) + GAP) for item in rest]
        column, _, rows = structure_grid(widths, width)
        pages.append("<h2>Not shown in the scheme</h2>" + "".join(
            _band([_structure_cell(rest[place], max(column * span, widths[place]), f'<span class="name">{escape(rest[place]["caption"][0])}</span>',
                                   _caption(rest[place]), align="left") for place, span in row], above=14 if number else 6)
            for number, row in enumerate(rows)))
    # 5. the amounts in every timepoint, the LC-MS integration, then what is not explained
    last = [_amounts_html(amounts)] if amounts["timepoints"] else []
    last += [_lc_html(table) for table in report.get("lc", [])]
    if report["analyzed"]:
        left_over = report["unexplained"]
        last.append('<h2>Not explained</h2>' + (
            _table(["Where", "What"], [[escape(item["where"]), escape(item["text"])] for item in left_over], widths=(16, 84)) if left_over else
            "<p>Nothing is recorded as unexplained. That is not proof that every signal is accounted for: without measured "
            "amounts or an LC-MS run the app does not count what is left over.</p>"))
    if explained:   # the model's words, signal by signal: so the chemist sees that no distinctive signal was skipped
        last.append('<h2>Distinctive signals the consultation explained</h2>'
                    "<p>What the model took each signal for; its words, not results of the app.</p>"
                    + "".join(f'<p class="small">{escape(line)}</p>' for line in explained))
    if report.get("asked"):   # the chemist's questions about signals, the model's words
        last.append('<h2>Questions asked about signals</h2>'
                    "<p>Each question and its answer, newest first; the model's words, not results of the app.</p>"
                    + "".join(f'<p class="small">{escape(line)}</p>' for line in report["asked"]))
    advice = report.get("next") or {}
    if advice:
        parts = ['<h2>What to run next</h2>',
                 "<p>Each step below is predicted to help, from predicted shifts alone; none is certain to."
                 + (" This advice is from the last analysis: a compound or a spectrum has changed since." if advice["stale"] else "") + "</p>"]
        for case in advice["cases"]:
            parts.append(f'<h3>{escape(case["open"])}</h3>')
            for step in case["steps"]:
                parts.append(f'<p><b>{escape(step["head"])}</b></p>' + "".join(f"<p>{escape(line)}</p>" for line in step["lines"])
                             + (_notes([step["checked"]]) if step["checked"] else ""))
        parts += [f"<p>{escape(line)}</p>" for line in advice["acquisition"]]
        last.append("".join(parts))
    if last:
        pages.append(_rule(14, 14).join(last))   # one part under the other, a hairline between
    return _page(pages)


STALE = "These results are from the last analysis. A compound or a spectrum has changed since: analyze again to bring them up to date."


ZONES = {"injection": "injection", "wash": "column wash"}


def _flask_html(flask, full) -> str:
    """What is in the flask as the panel shows it: one row per compound by amount, the unit and its basis, the shares
    explained and what is open (each open signal in the full report, their count in the short one)."""
    from .flask_panel import evidence_html, percent   # here: flask_panel draws structures through scheme_strip, which imports this
    basis = flask["basis"]
    rows = [[f'<span class="name">{escape(row["name"])}</span> <span class="small">{escape(row["origin"])}</span>'
             + "".join(f'<br><span class="small">+ {escape(form["name"])}' + (f' {form["amount"]:.2f}' if form["amount"] is not None else "") + "</span>"
                       for form in row["forms"])
             + "".join(f'<br><span class="small">{number}. {escape(step)}</span>' for number, step in enumerate(row["steps"], 1)),
             ((("≈" if row["by"] == "UV" else "") + f'{row["amount"]:.2f}'
               + (f' <span class="small">({row["low"]:.2f}–{row["high"]:.2f})</span>' if row["low"] is not None and row["high"] - row["low"] > .005 else "")
               + (' <span class="small">' + ", ".join(filter(None, (f'{row["mmol"]:.3f} mmol' if row.get("mmol") is not None else "",
                                                                     row.get("percent_words")))) + "</span>"
                  if row.get("mmol") is not None or row.get("percent_words") else "")
               + f'<br><span class="small">{escape(row["how"])}</span>'
               + "".join(f'<br><span class="small" style="color:{COLORS["red_dark"]};">{escape(flag)}</span>' for flag in row["flags"]))
              if row["amount"] is not None else "–"),
             _badge(row["word"]), evidence_html(row["marks"])] for row in flask["rows"]]   # one line each: the page holds the scheme too
    lines = ([basis["sentence"]] if basis else ["No amounts: no compound has a ¹H signal of its own to integrate."]) + (
        [flask["assumption"]] if flask.get("assumption") else [])
    shares = [f"¹H integral explained by the listed compounds: {percent(flask['explained_1h'])}"]
    if flask["explained_uv"] is not None:
        shares.append(f"UV area explained: {percent(flask['explained_uv'])}")
    lines += [item["sentence"] for item in flask["balance"]]
    if flask["not_found"]:
        shares.append("Not found: " + ", ".join(flask["not_found"]))
    lines.append(" · ".join(shares) + ".")
    signals, components = flask.get("open_signals") or [], flask["open_components"]
    if signals or components:
        lines.append(f"Open: {len(signals)} NMR signal{'' if len(signals) == 1 else 's'} and {len(components)} LC-MS "
                     f"component{'' if len(components) == 1 else 's'} no listed or known compound explains"
                     + (", listed below." if full else "; Full details lists them."))
    opened = [f"Fragment built from open signals: {fragment['text']}" + (f", {fragment['per_standard']:.2f} per standard"
                                                                          if fragment["per_standard"] is not None else "")
              for fragment in flask.get("fragments") or []] + [item["text"] for item in signals] + [
        f"LC-MS {part['minutes']:.2f} min, " + (f"M {part['mass']:.1f}" if part["mass"] is not None else "does not ionize")
        + (f", {100 * part['uv_share']:.0f} % of the UV area" if part["uv_share"] else "") for part in components] if full else []
    return ('<h3>In the flask</h3>' + _table(["Compound", basis["short"].replace("per ", "Amount per ") if basis else "Amount",
                                               "Result", "Evidence"], rows, widths=(40, 18, 14, 28), marks=[_marker(row) for row in flask["rows"]])
            + _notes(lines) + "".join(f'<p class="small" style="color:{COLORS["red"]};">{escape(line)}</p>' for line in opened))


def _lc_html(table) -> str:
    """One LC-MS run's integrated peaks as the LC-MS viewer shows them, with the structure each peak is marked as."""
    from ...lc_integration import RULES

    rows = []
    for row in table["rows"]:
        share = f'{100 * row["share"]:.1f}%' if row["share"] is not None else ZONES.get(row["zone"], "")
        proposed, mass = row.get("proposed"), row["mass"] or ""
        if proposed:   # the language model's claim, which the app has not confirmed: said as the model's, as in the viewer
            structure = f'{_mark(row)}{escape(proposed["structure"])} <i>(proposed by the language model)</i>'
            mass = mass or f'm/z {proposed["mz"]:.1f} {proposed["adduct"]}, by the model'
        else:
            structure = (f'{_mark(row)}{escape(row["structure"])}' + (" (assigned by you)" if row["assigned_by_chemist"] else "")
                         if row["structure"] else "–")
        rows.append([f'{row["apex"]:.2f}', f'{row["area"]:.1f}', share, escape(RULES[row["rule"]] + (" · by you" if row["by"] == "chemist" else "")),
                     structure, escape(mass)])
    told = "integration edited by you" if table["edited"] else "the app's integration; edit it in the LC-MS viewer"
    return (f'<h2>LC-MS: {escape(table["name"])}</h2>'
            + _table(["Apex (min)", "Area", "Share", "Baseline", "Structure", "Mass"], rows, numeric=(0, 1, 2),
                     widths=(9, 11, 9, 17, 26, 28))
            + _notes([f'{table["trace"]} trace, {told}. Areas in mAU·s. A share is of all peak areas outside the injection and the column wash, '
                      "on this trace; it is not an amount: compounds absorb differently."]))


def _amounts_html(amounts) -> str:
    rows = [[f'<span class="name">{escape(row["name"])}</span>'] + [escape(cell) for cell in row["cells"]] for row in amounts["rows"]]
    return ('<h2>Amounts in each timepoint</h2>'
            + _table(["Compound"] + amounts["timepoints"], rows, numeric=tuple(range(1, len(amounts["timepoints"]) + 1)),
                     marks=[_marker(row) for row in amounts["rows"]]) + _notes(amounts["notes"]))


def _page(pages) -> str:
    breaks = "".join(page if index == 0 else f'<div style="page-break-before:always;">{page}</div>' for index, page in enumerate(pages))
    # Arial has no subscript digits ("CH₃" printed as "CH" and an empty box): write them as markup.
    breaks = breaks.translate({0x2080 + digit: f"<sub>{digit}</sub>" for digit in range(10)})
    return f"<html><head><style>{STYLE}</style></head><body>{breaks}</body></html>"


def page_width(layout=None) -> float:
    """The width in points that ``html`` is to be written for."""
    return (layout or page_layout()).paintRect(QPageLayout.Unit.Point).width()


def document(report, text, layout=None) -> QTextDocument:
    """``html``'s text laid out in pages of ``layout`` (default ``page_layout()``); one document unit is one point."""
    layout = layout or page_layout()
    page = layout.paintRect(QPageLayout.Unit.Point)
    made = QTextDocument()
    made.setDefaultFont(_font(9))
    made.setDocumentMargin(0)
    made.setPageSize(QSizeF(page.width(), page.height() - FOOT))
    made.setHtml(text)
    _keep_together(made)
    made.setMetaInformation(QTextDocument.MetaInformation.DocumentTitle, report["title"])
    made.setProperty("foot", f'{report["title"]} · {report["date"]} · Shift Happens')
    made.setProperty("layout", layout)
    made.pills, made.rules = _marks(made)
    return made


def _keep_together(made) -> None:
    """Move to the next page what the text document would cut at the foot of a page (its layout cuts between any two
    lines). No row of a table is cut: the row goes to the next page. A table of up to ``BAND`` rows (a row of
    structures with their names and result words) stays whole, and so do the headings of a longer one with its first
    row. A heading, a rule or a paragraph marked ``LEAD`` is not left behind by the text, picture or table that
    follows it."""
    layout, high = made.documentLayout(), made.pageSize().height()
    before = QTextFormat.PageBreakFlag.PageBreak_AlwaysBefore

    def page(y):
        return int(y // high)

    def move(block):   # to the top of the next page, unless it is at the top of one
        form = block.blockFormat()
        if layout.blockBoundingRect(block).top() % high > 1 and form.pageBreakPolicy() != before:
            form.setPageBreakPolicy(before)
            form.setTopMargin(0)   # the room over it was room between two parts of one page
            if form.headingLevel() == RULE_LEVEL:   # a rule that begins a page is not drawn (``_marks``) and takes no room
                form.setBottomMargin(0)
            QTextCursor(block).setBlockFormat(form)

    def fit(table, lead):
        moved = False
        for _ in range(table.rows() + 1):
            cells = [[table.cellAt(row, column) for column in range(table.columns())] for row in range(table.rows())]
            rows = [(min(layout.blockBoundingRect(cell.firstCursorPosition().block()).top() for cell in row),
                     max(layout.blockBoundingRect(cell.lastCursorPosition().block()).bottom() for cell in row)) for row in cells]
            start = layout.blockBoundingRect(lead).top() if lead is not None else rows[0][0]
            through = rows[-1 if len(rows) <= BAND else 1][1]   # what must stand on the page where the table or its heading begins
            if not moved and page(start) != page(through - .5) and through - start <= high:
                if lead is not None:
                    move(lead)
                else:
                    form = table.frameFormat()
                    form.setPageBreakPolicy(before)
                    table.setFrameFormat(form)
                moved = True
                continue
            cut = next((row for row, (top, bottom) in enumerate(rows) if row and page(top) != page(bottom - .5) and bottom - top <= high), None)
            if cut is None:
                return
            cut = min(cut, max(len(rows) - 2, 2))   # not the last row alone: the one above it goes with it
            edit = QTextCursor(made)
            edit.beginEditBlock()   # one change to lay out again, not one per cell
            for cell in cells[cut - 1]:   # the row above ends the page: the cut row then begins the next one
                form = cell.format().toTableCellFormat()
                form.setBottomPadding(form.bottomPadding() + (page(rows[cut][0]) + 1) * high - rows[cut][0])
                cell.setFormat(form)
            edit.endEditBlock()

    lead = None   # the first of the headings, rules and marked paragraphs that stand right before the place looked at
    place = made.rootFrame().begin()
    while not place.atEnd():
        frame, block = place.currentFrame(), place.currentBlock()
        if frame is not None:
            rect = layout.frameBoundingRect(frame)
            if isinstance(frame, QTextTable) and (lead is not None or page(rect.top()) != page(rect.bottom() - .5)):
                fit(frame, lead)
            lead = None
        elif block.blockFormat().headingLevel() or block.userState() == LEAD:
            lead = lead or block
            following = QTextFrame.iterator(place)
            following += 1
            if not following.atEnd() and following.currentFrame() is None:   # a table that follows is looked at in its turn
                text = following.currentBlock()
                line = text.layout().lineAt(0)
                if line.isValid() and page(layout.blockBoundingRect(lead).top()) != page(layout.blockBoundingRect(text).top() + line.y() + line.height() - .5):
                    move(lead)
        elif block.length() > 1:
            lead = None
        place += 1


def _marks(made) -> tuple[list[tuple[QRectF, str, str]], list[QLineF]]:
    """What ``_draw_page`` paints under the laid-out text: the pill of each result word (``_badge``) as its
    rectangle, fill and outline, and the rules (``_rule``) as lines. A rule that begins a page is left out."""
    layout, high, wide = made.documentLayout(), made.pageSize().height(), made.pageSize().width()
    pills, rules = [], []
    block = made.begin()
    while block.isValid():
        if "\xa0\xa0" in block.text():   # a badge's word stands between two pairs of hard spaces; a rule is one pair
            rect = layout.blockBoundingRect(block)
            for part in block.textFormats():
                mark = part.format.toolTip().split()
                if mark[:1] == [RULE]:
                    above = layout.blockBoundingRect(block.previous())
                    if above.bottom() // high >= rect.top() // high:
                        rules.append(QLineF(0., rect.center().y(), wide, rect.center().y()))
                elif mark[:1] == [PILL]:
                    line = block.layout().lineForTextPosition(part.start)
                    left, right = line.cursorToX(part.start)[0], line.cursorToX(part.start + part.length)[0]
                    # around the word's capitals, which stand on the line's baseline
                    pills.append((QRectF(rect.x() + left, rect.y() + line.y() + line.ascent() - 8.5, right - left, 11.), mark[1], mark[2]))
        block = block.next()
    return pills, rules


def _draw_page(made, painter, index) -> None:
    """Draw one page of ``document()``'s result at the painter's origin, in points: the rules and the pills of its
    result words, the text over them, and its foot line."""
    page = made.pageSize()
    painter.save()
    painter.translate(0, -index * page.height())
    clip = QRectF(0, index * page.height(), page.width(), page.height())
    painter.setClipRect(clip)
    painter.setPen(QPen(QColor(COLORS["grey_200"]), .5))
    painter.drawLines([line for line in made.rules if clip.contains(line.p1())])
    smooth = painter.testRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    for rect, fill, outline in made.pills:
        if rect.intersects(clip):
            painter.setPen(QPen(QColor(outline), .5))
            painter.setBrush(QColor(fill))
            painter.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, smooth)
    context = QAbstractTextDocumentLayout.PaintContext()
    context.clip = clip
    made.documentLayout().draw(painter, context)
    painter.restore()
    painter.setFont(_font(7))
    painter.setPen(QColor(COLORS["grey_600"]))
    foot = QRectF(0, page.height() + 4, page.width(), FOOT - 4)
    painter.drawText(foot, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, made.property("foot") or "")
    painter.drawText(foot, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, f"{index + 1} of {made.pageCount()}")


def paint(made, device) -> None:
    """Draw every page on a paged device: a ``QPdfWriter`` or a ``QPrinter`` whose page layout is already set."""
    painter = QPainter(device)
    scale = device.pageLayout().paintRectPixels(device.resolution()).width() / made.pageSize().width()
    painter.scale(scale, scale)
    for index in range(made.pageCount()):
        if index:
            device.newPage()
        _draw_page(made, painter, index)
    painter.end()


def page_image(made, index, width) -> QImage:
    """One page as a picture ``width`` pixels wide, margins included, for the preview."""
    layout = made.property("layout")
    full, inner = layout.fullRect(QPageLayout.Unit.Point), layout.paintRect(QPageLayout.Unit.Point)
    scale = width / full.width()
    image = QImage(int(width), int(round(full.height() * scale)), QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.white)
    painter = QPainter(image)
    painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    painter.scale(scale, scale)
    painter.translate(inner.left(), inner.top())
    _draw_page(made, painter, index)
    painter.end()
    return image


def save_pdf(made, path) -> None:
    """Write the report as a PDF file. Qt's PDF writer is used, not a printer: on a computer whose default printer
    is an unreachable network printer, making a ``QPrinter`` alone takes about a minute."""
    from PySide6.QtGui import QPdfWriter

    writer = QPdfWriter(str(path))
    writer.setPageLayout(made.property("layout"))
    writer.setResolution(600)
    writer.setTitle(made.metaInformation(QTextDocument.MetaInformation.DocumentTitle))
    writer.setCreator("Shift Happens")
    paint(made, writer)


def export_pdf(project, path) -> None:
    """Write the report of the analysis in the folder ``project`` as a PDF, without a window (the command line's ``--export``)."""
    from PySide6.QtWidgets import QApplication

    from ..fonts import configure_fonts
    from .session import Session

    if QApplication.instance() is None:
        configure_fonts(QApplication([]))   # kept alive by Qt; an application of the caller's own has its fonts already
    session = Session(project)
    try:
        report = collect(session)
        save_pdf(document(report, html(report, session.spectrum, page_width())), path)
    finally:
        session.close()
