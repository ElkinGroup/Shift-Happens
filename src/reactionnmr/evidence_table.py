"""One compact block of evidence per listed compound, for both Claude modes to judge from: the app shows the
model the evidence and defers to the model's decision.

``table(store, sample_id)`` reads what the comparison and the amounts already hold for the timepoint (its saved
comparison, the claims of a 1H-only timepoint, the floors of the spectra, the LC-MS case, the measured amounts) and
measures nothing again. ``lines(block)`` is the block in two or three lines for the sheet.
"""
from __future__ import annotations


def _round(value):
    return [round(float(part), 2) for part in value] if isinstance(value, (list, tuple)) else round(float(value), 3)


def _block(row, names, amounts, fragments, fluorine_at=None):
    from . import result_text
    state, reason = result_text.result(row, names, fragments)
    distinct, fit, claims = row.get("distinct") or {}, row.get("mixture_fit") or {}, row.get("claims") or {}
    seen, not_seen = [], []
    for item in distinct.get("seen") or []:
        seen.append({"kind": item["kind"], "predicted": _round(item["position"]), "observed": _round(item.get("peak") or item["position"]),
                     "how": "cross-peak" if len(item["position"]) > 1 else "line"})
    for item in distinct.get("near") or []:
        seen.append({"kind": item["kind"], "predicted": _round(item["position"]), "observed": None, "how": "near"})
    for claim in claims.get("items") or []:
        how = (f"own type {claim.get('multiplicity')}" if claim.get("own") else
               f"{claim.get('multiplicity')}, shared" if claim["how"] != "shift only" else "shift only, shared" if claim.get("shared_with") else "shift only")
        seen.append({"kind": "1H", "predicted": _round(claim["predicted"]["ppm"]), "observed": _round(claim["ppm"]), "how": how})
    for key, kind in (("fluorine", "19F"), ("phosphorus", "31P")):
        for signal in (row.get(key) or {}).get("signals") or []:
            # the comparison keeps the 19F and 31P items' ids ("F5", "P2"): their shifts are the typed table's items
            where = signal.get("ppm") if isinstance(signal, dict) else (fluorine_at or {}).get(signal)
            label = signal if isinstance(signal, str) else signal.get("id", "")
            seen.append({"kind": kind, "predicted": None, "observed": _round(where) if isinstance(where, (int, float)) else None,
                         "how": f"line of its kind{f' ({label})' if label else ''}"})
    case = row.get("lcms_seen") or row.get("lcms_overruled") or row.get("lcms_case") or {}
    if case and (row.get("lcms_seen") or row.get("lcms_overruled") or case.get("seen")):
        ions = case.get("ions") or []
        seen.append({"kind": "LC-MS", "predicted": None, "observed": case.get("retention_time_min"),
                     "how": ", ".join(f"{ion.get('adduct')} {ion.get('mz', 0):.2f}" for ion in ions[:2] if isinstance(ion, dict)) or "its mass"})
    floor = distinct.get("floor") or {}
    limit = f"{100 * floor['least_fraction']:.2g} % of {names.get(floor.get('against'), 'the reference')}" if floor.get("least_fraction") else None
    partners = list(distinct.get("shares_with_names") or []) or [names.get(other, other) for other in fit.get("trades_with") or []]
    for item in distinct.get("missing") or []:
        not_seen.append({"kind": item["kind"], "predicted": _round(item["position"]),
                         "limit": limit if ("HSQC" if item["kind"] == "HMQC" else item["kind"]) == floor.get("kind") else None,
                         "hidden_by": partners or None})
    bound = (f"at most {limit}" if state == "not_found" and limit else
             f"at most {100 * fit['high']:.1f} % of the fitted mixture" if state == "not_found" and fit.get("high") is not None else None)
    measured = amounts.get(row["candidate_id"])
    predicted = {"1H": sorted({_round(claim["predicted"]["ppm"]) for claim in claims.get("items") or []}),
                 "C-H": sorted(_round(item["position"]) for kind in ("seen", "near", "missing") for item in distinct.get(kind) or []
                               if item["kind"] in ("HSQC", "HMQC"))}
    return {"name": names.get(row["candidate_id"], row["candidate_id"]), "word": result_text.WORDS.get(state, state), "state": state,
            "why": reason.split(". ")[0].rstrip(".") + ".", "seen": seen, "not_seen": not_seen, "bound": bound,
            "amount": measured, "partners": partners, "predicted": {key: value for key, value in predicted.items() if value},
            "undecided": state not in ("found", "not_found")}


def table(store, sample_id) -> dict:
    """``{candidate id: block}`` for every listed compound of the timepoint's saved comparison (see the module); {}
    before an analysis."""
    from .screening_workflow import saved_screen
    screen = saved_screen(store, sample_id)
    if not screen:
        return {}
    candidates = {item["id"]: item for item in store.list("candidate")}
    names = {key: item.get("name") or item.get("smiles") or key for key, item in candidates.items()}
    amounts = {}
    try:
        from . import tubes
        for tube in (tubes.compute(store, screen) or {}).get("tubes", []):
            if tube["sample_id"] != sample_id or not tube.get("measured"):
                continue
            against = names.get((tube.get("reference") or {}).get("id"))
            for row in tube["measured"]["rows"]:
                if row.get("amount") is not None:
                    amounts[row["id"]] = {"value": round(row["amount"], 3), "low": row.get("low"), "high": row.get("high"), "against": against}
    except Exception:   # the amounts are part of the block, not a reason for it to fail
        amounts = {}
    fluorine_at = {}
    try:   # the 19F and 31P items' shifts by id, for the signals a compound is credited with
        from .signal_table import table as signal_table
        for entry in (signal_table(store, sample_id) or {}).get("other_spectra", []):
            if entry.get("isotopes") in (["19F"], ["31P"]):
                fluorine_at.update({item["id"]: item["ppm"] for item in entry.get("items", [])})
    except Exception:
        fluorine_at = {}
    found = {}
    for row in screen["results"]:
        if not candidates.get(row["candidate_id"], {}).get("included", True):
            continue
        try:
            found[row["candidate_id"]] = _block(row, names, amounts, screen.get("fragments"), fluorine_at)
        except Exception as error:   # one compound's bad field never blanks the others' blocks
            found[row["candidate_id"]] = {"name": names.get(row["candidate_id"], row["candidate_id"]), "word": "", "state": "", "why": "",
                                          "seen": [], "not_seen": [], "bound": None, "amount": amounts.get(row["candidate_id"]),
                                          "partners": [], "predicted": {}, "undecided": True,
                                          "problem": f"its evidence could not be read ({type(error).__name__}: {error})"}
    return found


def lines(block) -> list[str]:
    """The block in two or three lines: word and why; what is seen and not seen; bound, amount and partners."""
    def where(value):
        return "/".join(f"{part:g}" for part in value) if isinstance(value, list) else f"{value:g}" if value is not None else "?"
    if block.get("problem"):
        return [f"{block['name']}: {block['problem']}."]
    head = f"{block['name']}: {block['word']}. {block['why']}"
    seen = "; ".join(f"{item['kind']} {where(item['observed'] if item['observed'] is not None else item['predicted'])} ({item['how']})"
                     for item in sorted(block["seen"], key=lambda item: item["kind"] == "1H")[:6])   # 2D, 19F and ions first: fewer, and decisive
    missing = "; ".join(f"{item['kind']} {where(item['predicted'])}" + (f" (limit {item['limit']})" if item["limit"] else "")
                        for item in block["not_seen"][:4])
    middle = " | ".join(part for part in (f"seen: {seen}" if seen else "", f"not seen: {missing}" if missing else "") if part)
    tail = " | ".join(part for part in (
        block["bound"] or "",
        f"amount {block['amount']['value']} per {block['amount']['against']}" if block.get("amount") else "",
        f"shares signals with {', '.join(block['partners'][:3])}" if block["partners"] else "") if part)
    return [line for line in (head, middle, tail) if line]
