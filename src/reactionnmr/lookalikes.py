"""Look-alike compounds: the listed compounds the spectra cannot tell apart, gathered by the signals they share.

A chemist's run of 1H + 19F with a consultation listed 23 compounds as "Cannot tell apart", one card each; most were
the model's proposals sharing one fluoropiperidine's signals, and they buried the few compounds that mattered.
The structure bank and the report show each set below as one folded group, and
the model's proposals that nothing speaks for as one fold "Considered, no evidence".

What a compound shares is read from the comparison, strongest first:

- with an HSQC, ¹³C or COSY spectrum (``row["distinct"]``): the listed compounds whose predicted signals cover all of
  its own (``shares_with``); compounds linked that way, each of them Cannot tell apart, are one group;
- else the ¹⁹F signals it fits (``row["fluorine"]["signals"]``): compounds that fit the same set are one group;
- with a ¹H spectrum alone, the look-alike set the 1H fit needs as a whole (``row["mixture_fit"]["group"]``,
  ``screen["mixture_fit"]["groups"]``): its members are one group, and the set has a word of its own;
- else, with a ¹H spectrum alone, the 1H fit can lower it to nothing and let the others take its peaks. Which others
  (``trades_with``) is no signal set: on that run nearly every compound traded with the same two found ones, so
  these compounds are one group, "their ¹H signals are explained by the other listed compounds".

No compound is moved from one word to another here: this only orders what the comparison said.
"""
from __future__ import annotations

NUCLEI = {"HSQC": "HSQC", "13C": "¹³C", "COSY": "COSY", "HMBC": "HMBC"}
CONSULTED = "suggested by the consultation"   # ``candidate["origin"]`` of a structure a language model proposed


def key(row: dict | None) -> tuple[str, tuple]:
    """What a Cannot-tell-apart compound shares, as ``(kind, signals)``: ``("2D", partner ids)``, ``("1H-set", (set
    id,))``, ``("19F", signal ids)`` or ``("1H", ())``."""
    row = row or {}
    distinct = row.get("distinct") or {}
    if distinct.get("status") == "indistinguishable":
        return "2D", tuple(sorted(distinct.get("shares_with") or ()))
    if (row.get("mixture_fit") or {}).get("group"):
        return "1H-set", (row["mixture_fit"]["group"],)
    signals = (row.get("fluorine") or {}).get("signals") or ()
    if signals:
        return "19F", tuple(sorted(set(signals)))
    return "1H", ()


def no_evidence(structures: list[dict], results: dict, fits_mass) -> list[str]:
    """The model's proposals that nothing speaks for, in the order given: a structure the consultation suggested and the
    chemist has not kept, compared with the spectra, that has no signal of its own (Cannot tell apart, or Not checked
    because nothing here can show it) and that no observed mass fits (``fits_mass(smiles)``).

    ``structures`` are ``Session.structures()`` rows; ``results`` maps their ids to ``Session.result`` of the
    timepoint (None before it is analyzed). A Not checked one that is ``stale`` was added since the analysis and waits
    for the next: it is no part of this.
    """
    def idle(result):
        return result["state"] == "apart" or result["state"] == "not_checked" and not result.get("stale")

    return [row["id"] for row in structures
            if row.get("origin") == CONSULTED and not row.get("kept") and results.get(row["id"]) and idle(results[row["id"]])
            and not fits_mass(row.get("smiles") or "")]


def groups(rows: dict, apart: list[str]) -> list[dict]:
    """The compounds of ``apart`` (ids whose word is Cannot tell apart, in the order to show them) gathered by what they
    share: ``[{"kind", "signals", "ids"}]`` in the order of each group's first member. ``rows`` maps ids to the
    comparison's rows. A compound that shares with none of the others is a group of one."""
    keys = {identifier: key(rows.get(identifier)) for identifier in apart}
    found, joined = [], {}
    for identifier in apart:
        kind, signals = keys[identifier]
        if kind == "2D":
            # Linked compounds are one group (as next_experiment.cases joins them); partners judged otherwise (found,
            # tentative) are no members, only the reason a compound has no signal of its own.
            linked = {identifier, *(other for other in signals if other in keys and keys[other][0] == "2D")}
            gathered = [group for group in found if group["kind"] == "2D" and linked & set(group["ids"])]
            for group in gathered:
                found.remove(group)
                linked |= set(group["ids"])
            found.append({"kind": "2D", "signals": (), "ids": [other for other in apart if other in linked]})
            continue
        group = joined.get((kind, signals))
        if group is None:
            group = joined[(kind, signals)] = {"kind": kind, "signals": signals, "ids": []}
            found.append(group)
        group["ids"].append(identifier)
    place = {identifier: index for index, identifier in enumerate(apart)}
    return sorted(found, key=lambda group: place[group["ids"][0]])


def fluorine_places(record: dict | None, signals) -> list[float]:
    """The positions in ppm of 19F signals given by id, as the 19F evidence (``screen["fluorine"]``) records them."""
    by_id = {signal["id"]: signal["ppm"] for signal in (record or {}).get("signals", [])}
    return sorted((by_id[signal] for signal in signals if signal in by_id), reverse=True)


def shared_text(group: dict, fluorine: dict | None = None) -> str:
    """What the members of a group share, as words after "share": "these ¹⁹F signals: −165.07, −167.92 ppm"."""
    if group["kind"] == "19F":
        places = fluorine_places(fluorine, group["signals"])
        return ("their ¹⁹F signal" + ("s" if len(places) > 1 else "") + ": "
                + ", ".join(f"{ppm:.2f}".replace("-", "−") for ppm in places) + " ppm, and their ¹H signals") if places else "their ¹⁹F signals"
    if group["kind"] == "2D":
        return "all their predicted signals"
    if group["kind"] == "1H-set":
        return "the ¹H signals the spectrum needs from one of them"
    return "their ¹H signals with other listed compounds"


def headline(shared: str, count: int, also=()) -> str:
    """One line for ``count`` members of a group (``shared``: its ``shared_text``), naming the members shown elsewhere:
    "2 compounds share their ¹⁹F signals: −165.07, −167.92 ppm, and their ¹H signals, as do Product 1 and 1 more"."""
    also = list(also)
    named = also[:2] + ([f"{len(also) - 2} more"] if len(also) > 2 else [])
    listed = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1] if named else ""
    return (f"{count} compound{'' if count == 1 else 's'} share{'s' if count == 1 else ''} {shared}"
            + (f", as do{'es' if len(also) == 1 else ''} {listed}" if also else ""))


STEREO_REASON = ("The word is for the atoms and bonds. Which stereoisomer is there, or in what ratio, the full analysis did "
                 "not settle, and its one amount is for them together.")


def stereo_headline(name: str, count: int) -> str:
    """One line for the ``count`` listed stereoisomers that one compound of the Full analysis stands for."""
    return f"{name}: {count} stereoisomers the full analysis did not tell apart"


def split_text(members, steps) -> str:
    """Which next step is predicted to tell the members apart, from ``Session.next_steps`` rows: "HSQC is predicted to
    give 3 of 4 a signal of their own; ¹³C 2 of 4.", or what no NMR experiment can do. "" before there is advice."""
    members = set(members)
    helped = {}
    for row in steps:
        if row["kind"] in ("experiment", "solvent") and row["run"]:
            count = len(members & set(row["compound_ids"]))
            if count:
                helped[row["run"]] = max(helped.get(row["run"], 0), count)
    if helped:
        best = sorted(helped.items(), key=lambda item: -item[1])[:3]
        first, *rest = [f"{run} {count} of {len(members)}" for run, count in best]
        run, _, count = first.partition(" ")
        return (f"{run} is predicted to give {count} a signal of their own" + (f"; {'; '.join(rest)}" if rest else "")
                + ". See Next experiments.")
    open_here = [row for row in steps if members & set(row["open_ids"])]
    if not open_here:
        return ""
    others = sorted({row["run"] for row in open_here if row["kind"] == "other" and row["run"]})
    return ("No further NMR experiment in this solvent is predicted to tell them apart"
            + (f"; {' or '.join(others)} may." if others else ".") + " See Next experiments.")
