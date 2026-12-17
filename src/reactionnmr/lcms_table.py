"""The LC-MS table the sheet prints for both Claude modes: each compound the run shows, with the listed compounds its
ions match and the adduct, and each major ion no listed compound explains, with candidate formulas and the structure
the second pass reached for its mass.

Of 13 compounds the independent analyses rest on LC-MS or UV alone the
two-call Analyze found 6, and it asked one LC-MS question in nine runs; the table is there for the model to find the mass
balance and hunt down anything that is missing. Nothing is measured here that Analyze has not: the components are the LC-MS
tab's (``lcms.components`` on the run's saved peaks and traces), a listed compound's mass is seen by the app's rule
(``lcms.combine``: a parent ion with a real peak in its own ion trace at ``lcms.SNR_PARENT`` or more, [M+H]+ or [M-H]-
among them, or with none, an in-source fragment of a group it has at that S/N; any other ion of its family there is a
clue), the open peaks are the ones ``headless.analyse_lcms`` saved,
and their structures are those the second pass kept (``headless.open_mass_words``). Only the formulas are worked out,
for the open peaks alone, each mass once and all of them within ``FORMULA_SECONDS``: they are named only when at most
``MOST_FORMULAS`` fit, as the question's own formula words do (at unit resolution hundreds fit a mass near 300, and
no order of them is reliable), else counted.
"""
from __future__ import annotations

MOST_IONS = 4          # ions said of one component, the tallest
MOST_FORMULAS = 3      # formulas of an open peak's neutral mass named when no more fit; more are counted
FORMULA_SECONDS = 2.   # all the open peaks' formulas: the table runs before pass 1 of a two-minute analysis
SAME_MIN = .02         # an open peak this close in time to a component is that component
MOST_WORDS = 160       # characters of the second pass's words on an open mass said in a line


def table(store, sample_id) -> dict:
    """``{"components": [...], "unmatched": [...]}`` for one timepoint's LC-MS run; both empty without a run.

    A component is ``{"id", "minutes", "uv_share", "lambda_max_nm", "neutral_mass", "ions": [{"ion", "mz", "snr"}],
    "listed": [{"candidate_id", "name", "adduct", "mz", "seen", "fragment" (only when True)}], "background", "contaminant", "line"}``; ``seen``
    is the app's rule for the mass (a parent ion at S/N 25 or more, or with none an in-source fragment of a group it has
    at S/N 25, then ``fragment`` True), False for a clue (a weak fragment, one another listed compound gives too, a lone [M+K]+).
    An unmatched entry is ``{"minutes", "mz": [up to three, tallest first], "uv_share", "new", "main_ion",
    "neutral_mass", "formulas": [formulas] when at most three fit, "fitting": how many fit (None: not worked out in
    time), "structure": the second pass's words or "", "line"}``."""
    import time

    from . import headless, lcms
    from .ions import family, group_losses, polarity_setting, preformed
    from .providers import load_settings

    settings = headless.run_settings(store, sample_id, load_settings(store))
    record = (store.list(headless.LCMS_EVIDENCE, id=sample_id) or [None])[-1]
    if not settings or not settings.get("lcms_peaks"):
        return {"components": [], "unmatched": []}
    tolerance = float(settings.get("mz_tolerance_da", .3))
    listed = [item for item in store.list("candidate") if item.get("included", True) and item.get("smiles")]
    from .consult import _drawn_elements, formulas
    elements = _drawn_elements(store) or None
    facts = (settings.get("lcms_run") or {}).get("facts") or {}
    ionization = facts.get("ionization")
    parts = lcms.components({"peaks": settings["lcms_peaks"], "detectors": lcms.run_detectors(store, settings.get("lcms_traces")),
                             "metadata": facts},
                            tolerance_da=tolerance, elements=set(elements) if elements else None,
                            preformed=preformed(item["smiles"] for item in listed), losses=group_losses(item["smiles"] for item in listed))
    default = polarity_setting(settings)
    families = {item["id"]: family(item["smiles"], ionization=ionization) for item in listed}
    names = {item["id"]: item.get("name") or item["smiles"] for item in listed}
    found = []
    for part in parts:
        ions = part.get("ions") or []
        matches = []
        for identifier, expected in families.items():
            hits = [(entry, ion) for entry in expected for ion in ions if abs(ion["mz"] - entry["mz"]) <= tolerance
                    and (entry["polarity"] is None or (ion.get("polarity") or default) in (None, entry["polarity"]))]
            if not hits:
                continue
            seen = [(entry, ion) for entry, ion in hits if lcms.parent_ion(entry["ion"]) and (ion.get("snr") or 0.) >= lcms.SNR_PARENT
                    and ion.get("role") not in ("fragment", "isotope")]
            if not any(lcms.first_ion(entry["ion"]) for entry, _ in seen):   # a lone [M+K]+ and the like (combine's rule)
                seen = []
            fragment = None
            if not seen:   # with no parent ion, a group's in-source fragment at S/N 25 (combine's rule)
                claimed = [(other["mz"], other["polarity"]) for key, ions_of in families.items() if key != identifier
                           for other in ions_of if lcms.first_ion(other["ion"]) or other.get("fragment")]
                fragment = lcms.in_source_fragment([{"adduct": entry["ion"], "mz": ion["mz"], "snr": ion.get("snr"), "role": ion.get("role"),
                                                     "fragment": entry.get("fragment"), "polarity": entry["polarity"], "pair": (entry, ion)}
                                                    for entry, ion in hits], claimed, tolerance)
            shown = ([fragment["pair"]] if fragment else
                     [pair for pair in seen if lcms.first_ion(pair[0]["ion"])] or seen or hits)   # what makes it seen, else the clue
            entry, ion = max(shown, key=lambda pair: ion_size(pair[1]))
            matches.append({"candidate_id": identifier, "name": names[identifier], "adduct": entry["ion"], "mz": round(float(ion["mz"]), 1),
                            "seen": bool(seen or fragment), **({"fragment": True} if fragment else {})})
        uv = part.get("uv") or {}
        entry = {"id": part.get("id"), "minutes": round(float(part["retention_time_min"]), 2),
                 "uv_share": uv.get("share"), "tic_share": part.get("tic_share"),
                 "lambda_max_nm": uv.get("lambda_max_nm"), "neutral_mass": part.get("neutral_mass"),
                 "ions": [{"ion": ion.get("ion"), "mz": round(float(ion["mz"]), 1), "snr": round(float(ion["snr"])) if ion.get("snr") else None}
                          for ion in (part.get("mass_from") or [])[:MOST_IONS]],
                 "listed": sorted(matches, key=lambda match: (not match["seen"], match["name"])),
                 "background": bool(part.get("background")), "contaminant": part.get("contaminant")}
        if entry["uv_share"] is None and entry["neutral_mass"] is None and not matches:   # neither a UV peak nor a mass: nothing to say
            continue
        entry["line"] = _component_line(entry)
        found.append(entry)
    unmatched, worked, started = [], {}, time.monotonic()
    for peak in (record or {}).get("open_peaks") or []:
        # its component: at its time, holding its tallest ion (several compounds elute within 0.01 min of each other)
        tallest = (peak.get("mz") or [None])[0]
        near = [entry for entry in found if abs(entry["minutes"] - peak["time_min"]) <= SAME_MIN + .005]
        near = [entry for entry in near if tallest is not None and any(abs(ion["mz"] - tallest) <= tolerance for ion in entry["ions"])] or near[:1]
        mass = near[0]["neutral_mass"] if near else None
        key = round(float(mass), 1) if mass is not None else None
        if key is not None and key not in worked and time.monotonic() - started < FORMULA_SECONDS:
            worked[key] = [formula for formula, _ in formulas(float(mass), elements or ["C", "H", "N", "O"], tolerance, ion=True)]
        fitting = worked.get(key)
        entry = {"minutes": round(float(peak["time_min"]), 2), "mz": [round(float(mz), 1) for mz in peak.get("mz") or []],
                 "uv_share": peak.get("uv_share"), "new": peak.get("new"), "main_ion": peak.get("main_ion"), "neutral_mass": mass,
                 "formulas": fitting if fitting is not None and len(fitting) <= MOST_FORMULAS else [],
                 "fitting": len(fitting) if fitting is not None else None,
                 "structure": headless.open_mass_words(store, sample_id, minutes=peak["time_min"], tolerance=tolerance)}
        entry["line"] = _unmatched_line(entry)
        unmatched.append(entry)
    return {"components": found, "unmatched": unmatched}


def ion_size(ion) -> float:
    return float(ion.get("snr") or ion.get("height") or 0.)


def _component_line(entry) -> str:
    """One component in words: "2.31 min · UV 41 % (254 nm) · M 180.1 from [M+H]+ 181.1 (S/N 820), [M+Na]+ 203.1 · C2
    Methyl cinnamate seen as [M+H]+"."""
    if entry["uv_share"] is not None:
        area_part = f"UV {100 * entry['uv_share']:.0f} %" + (f" ({entry['lambda_max_nm']:.0f} nm)" if entry["lambda_max_nm"] else "")
    elif entry.get("tic_share") is not None:
        area_part = f"TIC {100 * entry['tic_share']:.0f} %"
    else:
        area_part = "no UV peak"
    text = f"{entry['minutes']:.2f} min · {area_part}"
    if entry["neutral_mass"] is not None:
        text += f" · M {entry['neutral_mass']:.1f} from " + ", ".join(f"{ion['ion']} {ion['mz']:.1f}" + (f" (S/N {ion['snr']})" if ion["snr"] else "")
                                                                     for ion in entry["ions"])
    else:
        text += " · no ion at S/N 25"
    if entry["listed"]:
        text += " · " + "; ".join(f"{match['name']} " + ("seen as the fragment" if match.get("fragment") else "seen as" if match["seen"]
                                                         else "a clue only as") + f" {match['adduct']} {match['mz']:.1f}"
                                  for match in entry["listed"])
    else:
        text += " · no listed compound"
    if entry["contaminant"]:
        text += f" · a common contaminant: {entry['contaminant']}"
    elif entry["background"]:
        text += " · background"
    return text


def _unmatched_line(entry) -> str:
    """One major ion no listed compound explains: "4.47 min · m/z 349.1, 427.1 · UV 30 % · new · M 348.1: C20H20O5,
    C17H24O7, C24H20O2 · fits ... (second pass)"."""
    text = f"{entry['minutes']:.2f} min · m/z " + ", ".join(f"{mz:.1f}" for mz in entry["mz"])
    text += f" · UV {100 * entry['uv_share']:.0f} %" if entry["uv_share"] is not None else " · no UV peak"
    if entry["new"]:
        text += " · new"
    if entry["main_ion"] is not None:
        text += f" · main ion {entry['main_ion']:.1f} not the listed compound's there"
    if entry["neutral_mass"] is not None:
        text += f" · M {entry['neutral_mass']:.1f}: " + (
            "formulas not worked out (the table's time ran out)" if entry["fitting"] is None else "no formula of the flask's elements"
            if not entry["fitting"] else ", ".join(entry["formulas"]) if entry["formulas"] else f"{entry['fitting']} formulas of the flask's elements fit")
    if entry["structure"]:
        words = entry["structure"]
        text += " · " + (words if len(words) <= MOST_WORDS else words[:MOST_WORDS - 1].rsplit(" ", 1)[0] + " …")
    return text
