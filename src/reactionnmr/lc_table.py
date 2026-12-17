"""The integrated peak table of one LC-MS run, as the workbench's LC-MS viewer shows it: which trace, which integration,
which run peak elutes in each integrated peak, the structure each is marked as, and what the mass spectrometer says.

No Qt here: the viewer (``ui/workbench/lc_viewer.py``) and the report both read this, so that the two never differ.
"""
from __future__ import annotations

from . import lc_integration, lcms
from .ions import polarity_setting

MOST_KEPT = 32   # integrations and matches worked out and kept, by run and trace, before the oldest is forgotten
_automatic, _matches = {}, {}


def _keep(cache, key, value):
    cache[key] = value
    while len(cache) > MOST_KEPT:
        cache.pop(next(iter(cache)))
    return value


# ---- the traces of a run ---------------------------------------------------------------------------------------

def trace_key(kind, which):
    """The name a trace is kept under: a recorded channel's name ("DAD1E"), or "array 277 nm" for a wavelength drawn
    from the diode-array spectra."""
    return f"array {float(which):.0f} nm" if kind == "array" else str(which)


def choices(run) -> list[tuple[str, str]]:
    """(key, label) of the UV traces a run offers, in the viewer's order: every recorded channel other than the mass
    spectra, else the diode-array spectra at ``lcms.AREA_NM``."""
    found = [(detector["name"], f"{detector['labels'][0]:.0f} nm" if detector["kind"] == "UV" else detector["name"])
             for detector in run["detectors"] if detector["kind"] != "MS"]
    if not found and run.get("array") is not None:
        found = [(trace_key("array", lcms.AREA_NM), f"{lcms.AREA_NM:.0f} nm")]
    return found


def default_key(run):
    """The trace a run is opened on: its area channel (nearest 254 nm), else its first UV trace; None without any."""
    keys = [key for key, _ in choices(run)]
    return run["run"].get("area_channel") if run["run"].get("area_channel") in keys else (keys[0] if keys else None)


def trace_of(run, key):
    """(time, signal, what it is read from) of one trace of a run; ``what it is read from`` tells two reads of the same
    data apart from a run read again."""
    if key.startswith("array "):
        array = run["array"]
        time, signal = lcms.wavelength_trace(array, float(key.split()[1]))
        return time, signal, (id(array["data"]), key)
    detector = next(detector for detector in run["detectors"] if detector["name"] == key)
    return detector["time_min"], detector["data"][:, 0].astype(float), (id(detector["data"]), key)


def cached(experiment_id, key, run):
    """The app's integration of a trace when it has been worked out already, else None."""
    return _automatic.get((experiment_id, trace_of(run, key)[2]))


def automatic(experiment_id, key, run):
    """The app's integration of a trace (``lc_integration.automatic``), worked out once per read of the run. Its first
    call imports scipy.signal (about a second): make it off the window's thread."""
    time, signal, source = trace_of(run, key)
    found = _automatic.get((experiment_id, source))
    return found if found is not None else _keep(_automatic, (experiment_id, source),
                                                  lc_integration.automatic(time, signal, run["run"].get("zones")))


def time_of_mass(run, mz, within=.8):
    """The retention time (min) of the run's peak with the ion nearest an m/z; None when no ion is within ``within``."""
    gap, minutes = min(((abs(ion["mz"] - mz), peak["retention_time_min"]) for peak in run.get("peaks") or []
                        for ion in peak.get("ions") or []), default=(within, None))
    return minutes if gap < within else None


# ---- matching and rows -----------------------------------------------------------------------------------------

def matches(run, structures, assigned, tolerance, polarity, store=None, timepoint_id=None, app=True):
    """(fits by run peak time, the chemist's assignments as (minutes, structure id), open peaks by run peak time) of one
    run: which listed structure's mass is seen at which peak (``lcms.combine``'s rule), a reagent's adducts last, and
    the peaks no listed structure explains (``headless.open_peaks``: ``main_ion``, ``new``), read only with ``store``.
    ``app`` False (``Session.app_marks_shown``): the app's matches are not shown yet, so only the chemist's assignments
    are given, and no fits and no open peaks."""
    from .headless import open_mass_words, open_peaks
    from .providers import load_settings
    chosen = [(record["peak"]["minutes"], record["candidate_id"]) for record in assigned
              if record["by"] == "chemist" and record["peak"].get("minutes") is not None]
    if not app:
        return {}, chosen, {}
    combined = lcms.combine([(item["id"], item["name"], item["smiles"]) for item in structures], {}, (), tolerance,
                            run["peaks"], polarity_setting({"ms_polarity": polarity}))
    opened = {round(peak["time_min"], 4): peak for peak in open_peaks(store, timepoint_id, load_settings(store), combined)} if store else {}
    refused = lcms.pattern_refused(combined) if opened else {}
    for at, peak in opened.items():   # what the second pass made of its mass: a sum of the flask's compounds, structures or none
        peak["fits"] = open_mass_words(store, timepoint_id, minutes=peak["time_min"])
        peak["refused"] = refused.get(at, [])   # a listed structure's ion is here, with another isotope pattern
    return lcms.peak_fits(combined, {item["id"] for item in structures if item["role"] == "reagent"}), chosen, opened


def open_text(row, opened, fits, chosen) -> tuple[str, str]:
    """(a few words for the Structure column, the sentence behind them) of a row's peak that no listed structure explains:
    "Main ion not explained: m/z 330.3" where a structure is seen there but the peak's tallest ion is not its own, else
    "New peak, not assigned" (absent from a starting-material run) or "Not assigned", each followed by what the second
    pass made of the peak's mass when it kept that (``headless.open_mass_words``); empty for any other peak."""
    from .headless import open_peak_text
    peak = opened.get(round(row["lc"]["retention_time_min"], 4)) if row["lc"] and not row["zone"] else None
    if peak is None:
        return "", ""
    sentence = open_peak_text(peak)
    sentence = sentence[0].upper() + sentence[1:] + ("." if peak.get("main_ion") is not None else
                                                      ". No listed structure's mass explains its ions.")
    if peak.get("main_ion") is not None and row_fits(row, fits):
        return f"main ion not explained: m/z {peak['main_ion']:.1f}", sentence
    if peak.get("main_ion") is not None or row_fits(row, fits) or row_chosen(row, chosen):
        return "", ""
    fits = peak.get("fits") or ""   # "fits two units of ... less 2 H (C24H28N2O6); no structure reached by the app's steps"
    refused = "; ".join(peak.get("refused") or [])   # "m/z 265.1 fits ... as [M+H]+, but its isotope pattern is not that of Br (...)"
    return (("New peak, not assigned" if peak.get("new") else "Not assigned") + (f": {fits}" if fits else "") + (f"; {refused}" if refused else ""),
            sentence + (f" Its mass {fits}." if fits else "") + (f" {refused[0].upper()}{refused[1:]}." if refused else ""))


def more_text(fits) -> str:
    """What follows the best structure's name in the Structure column when several listed structures' masses are seen
    at one peak: "; and 4 more", or, when they all read alike (isomers the app listed by mechanism without names, each
    "C24H28N2O6 (by mechanism)"), that they are isomers which the mass cannot tell apart."""
    if len(fits) < 2:
        return ""
    if len({fit["name"] for fit in fits}) == 1:
        return f": {len(fits)} isomers listed, which the mass cannot tell apart"
    return f"; and {len(fits) - 1} more"


def kept_matches(experiment_id, run, structures, assigned, tolerance, polarity):
    """``matches`` without open peaks, worked out once for the same run, structures, assignments and settings."""
    key = (experiment_id, id(run["peaks"]), tuple((item["id"], item["smiles"], item["role"]) for item in structures),
           tuple((record["id"], record["candidate_id"], str(record["peak"])) for record in assigned), tolerance, polarity)
    found = _matches.get(key)
    return found if found is not None else _keep(_matches, key, matches(run, structures, assigned, tolerance, polarity))


def rows(peaks, integrated, listed=(), components=None):
    """One row per integrated peak, with the run's peak (ions, matches) that elutes in it, then one per peak in
    ``listed`` that the integration does not hold (ions only, or a UV peak not on this trace). The injection and the
    column wash come last. A row is ``{"time", "start", "end", "peak"`` (the integrated peak or None), ``"lc"`` (the
    run's peak or None), ``"zone", "component"}``.

    With ``components`` (``lcms.components``) a row is one compound instead: each integrated peak takes the UV
    component whose apex it holds, and every other component is a row of its own; ``listed`` is not read."""
    if components is not None:
        return _component_rows(peaks, integrated, components)
    taken, found_rows = set(), []
    for found in integrated:
        inside = [peak for peak in peaks if found["start"] <= peak["retention_time_min"] <= found["end"] and id(peak) not in taken]
        match = min(inside, key=lambda peak: (peak.get("uv") is None, abs(peak["retention_time_min"] - found["apex"])), default=None)
        if match is not None:
            taken.add(id(match))
        found_rows.append({"time": found["apex"], "start": found["start"], "end": found["end"], "peak": found, "lc": match,
                           "zone": found["zone"], "component": None})
    for peak in listed:
        if id(peak) not in taken:
            start, end = lcms.peak_stretch(peak)
            found_rows.append({"time": peak["retention_time_min"], "start": start, "end": end, "peak": None, "lc": peak,
                               "zone": peak.get("zone"), "component": None})
    return sorted(found_rows, key=lambda row: (row["zone"] is not None, row["time"]))


def _component_rows(peaks, integrated, components):
    """``rows`` with one row per component. A component's run peak (``lc``) is the run peak at its retention time, a UV
    peak first: ``combine`` places structures and open peaks at the components' times, so they are the row's."""
    by_time = {}   # the run's peaks by rounded retention time: looked up per component, not scanned (a million rounds a table)
    for peak in peaks:
        by_time.setdefault(round(peak["retention_time_min"], 4), []).append(peak)

    def run_peak(component):
        return min(by_time.get(round(component["retention_time_min"], 4), ()), key=lambda peak: peak.get("uv") is None, default=None)

    taken, found_rows = set(), []
    for found in integrated:
        inside = [item for item in components if item["uv"] is not None and item["id"] not in taken
                  and found["start"] <= item["retention_time_min"] <= found["end"]]
        component = min(inside, key=lambda item: abs(item["retention_time_min"] - found["apex"]), default=None)
        if component is not None:
            taken.add(component["id"])
        held = [peak for peak in peaks if found["start"] <= peak["retention_time_min"] <= found["end"]]   # the zones have no component
        lc = run_peak(component) if component else min(held, key=lambda peak: (peak.get("uv") is None, abs(peak["retention_time_min"] - found["apex"])),
                                                         default=None)
        found_rows.append({"time": found["apex"], "start": found["start"], "end": found["end"], "peak": found, "lc": lc,
                           "zone": found["zone"], "component": component})
    for component in components:
        if component["id"] not in taken:
            found_rows.append({"time": component["retention_time_min"], "start": component["start_min"], "end": component["end_min"],
                               "peak": None, "lc": run_peak(component), "zone": None, "component": component})
    return sorted(found_rows, key=lambda row: (row["zone"] is not None, row["time"]))


def in_other_ions(fit, component) -> bool:
    """Whether a structure is seen at a compound's row only in its other ions (a smaller compound eluting there), not in
    the ions its neutral mass was read from."""
    own = [ion["mz"] for ion in component["ions"] if not ion.get("other")]
    return not any(abs(mz - other) <= .35 for mz in fit["mz"] for other in own)


def component_mass(component) -> tuple[str, str]:
    """(a few words for the Mass column, the sentence behind them) of one component: its neutral mass to one decimal,
    its isotope pattern and a saturated trace, or "doesn't ionize" for a UV peak with no ion."""
    if not component["ionizes"]:
        return "doesn't ionize", "A UV peak with no clear ion at its apex: the compound does not ionize in this run."
    found = list({item["mz"]: item for item in component["mass_from"]}.values())
    words = [f"M {component['neutral_mass']:.1f}"]
    sentence = [f"Neutral mass {component['neutral_mass']:.1f}, from {len(found)} ion{'s' if len(found) != 1 else ''}: "
                + ", ".join(f"{item['ion']} {item['mz']:.1f}" for item in found) + "."]
    if component.get("alternative"):   # two readings of one pair of ions: both, for the chemist to decide by eye
        from .lcms import alternative_text
        words[0] = f"M {component['neutral_mass']:.1f} or {component['alternative']['neutral_mass']:.1f}"
        sentence.append(alternative_text(component))
    if component.get("mass_note"):
        sentence.append(component["mass_note"][0].upper() + component["mass_note"][1:] + ".")
    if component["isotopes"]:
        words.append(f"{component['isotopes']['pattern']} pattern")
        sentence.append(f"{component['isotopes']['pattern']} isotope pattern: {component['isotopes']['note']}.")
    if component["fragments"]:
        losses = [(item["mz"], item["loss_formula"] or "{:.1f}".format(item["loss"])) for item in component["fragments"]]
        sentence.append("Fragments: " + ", ".join(f"m/z {mz:.1f} (loss of {loss})" for mz, loss in losses) + ".")
    if component["saturated"]:
        words.append("trace saturated")
        sentence.append("Trace saturated: an ion of this compound reaches the detector's largest count in the run, so its "
                        "height and its isotope ratios read low.")
    return " · ".join(words), " ".join(sentence)


def background_text(ions) -> tuple[str, str]:
    """(the Structure column's words, the sentence) of the one row the run's background ions are folded into."""
    listed = sorted(ions)
    shown = ", ".join(f"{mz}{'' if mode in (None, '+') else ' (−)'}" for mz, mode in listed)
    return (f"Background: {len(listed)} ion{'s' if len(listed) != 1 else ''}",
            f"Background ions, in no compound: m/z {shown}. Each peaks all along the run or keeps its level through it.")


def row_fits(row, fits):
    """The structures seen at a row's run peak; on a compound's row (``component``), those whose ions are among its ions
    (its own first, then the other ions here: a smaller compound's), as several components can share one retention time."""
    found = fits.get(round(row["lc"]["retention_time_min"], 4), []) if row["lc"] else []
    component = row.get("component")
    if component is None:
        return found
    found = [fit for fit in found if any(abs(mz - ion["mz"]) <= .35 for mz in fit["mz"] for ion in component["ions"])]
    return sorted(found, key=lambda fit: in_other_ions(fit, component))   # the compound's own structure before the other ions


def row_chosen(row, chosen):
    """The structures the chemist assigned to a row's peak."""
    return [identifier for minutes, identifier in chosen if row["start"] <= minutes <= row["end"] or abs(minutes - row["time"]) <= .05]


def told_of(assigned) -> list[tuple[float, str, str]]:
    """(minutes, structure id, "Full analysis" or "Quick analysis") of each peak of a run that an analysis gave a
    structure, from the run's assignments (``assignments.from_analysis``)."""
    return [(record["peak"]["minutes"], record["candidate_id"], record["source"]) for record in assigned
            if record["by"] == "analysis" and record["peak"].get("minutes") is not None]


def row_told(row, told) -> list[tuple[str, str]]:
    """(structure id, which analysis) for the structures an analysis assigned to a row's peak."""
    return [(identifier, source) for minutes, identifier, source in told if row["start"] <= minutes <= row["end"] or abs(minutes - row["time"]) <= .05]


def compound(row, fits, chosen, listed, told=()):
    """The id of the structure a row's peak is marked as: the chemist's assignment (a structure still in ``listed``),
    else the one a Quick or Full analysis gave the peak (``told``: ``told_of``), else the best-supported match unless
    it is a reagent's adduct; None for a peak no listed structure has."""
    mine = [identifier for identifier in row_chosen(row, chosen) if identifier in listed]
    said = [identifier for identifier, _ in row_told(row, told) if identifier in listed]
    found = row_fits(row, fits)
    return mine[0] if mine else said[0] if said else found[0]["id"] if found and not found[0]["reagent_adduct"] else None


def model_claims(store, timepoint_id) -> list[tuple[str, dict]]:
    """(structure id, claim) of every LC-MS peak a consultation said a structure it suggested accounts for, in the run
    of this timepoint (``consult.said``'s ``lc_peaks``, checked against the run when the reply was read)."""
    from . import consult
    return [(identifier, claim) for identifier, said in consult.said(store).items() for claim in said["lc_peaks"]
            if claim["sample_id"] == timepoint_id]


def proposal(row, claims, fits, kept, listed, own):
    """The language model's claim to draw on a row's peak, (structure id, claim), or None.

    A claim stays the model's proposal until its structure is kept by the chemist and the app's own mass rule
    (``row_fits``) sees that structure at the peak; from then on it is an ordinary fit and this returns None for it.
    ``own`` is the structure the row is marked as (``compound``, None for none): it is drawn as the model's proposal
    when the claim is for it; otherwise a claim is drawn only on a peak no structure marks. ``listed``: the
    structures that may be drawn."""
    if row["lc"] is None:
        return None
    at, seen = row["lc"]["retention_time_min"], {fit["id"] for fit in row_fits(row, fits)}
    pending = [(identifier, claim) for identifier, claim in claims
               if identifier in listed and abs(claim["retention_time_min"] - at) <= 1e-3 and not (identifier in kept and identifier in seen)]
    return next((item for item in pending if item[0] == own), None) or (pending[0] if pending and own is None else None)


def proposal_text(claim) -> str:
    """What the model claims of a peak, for a hover: the ion, its adduct and the model's reason."""
    return (f"m/z {claim['mz']:.1f} as {claim['adduct']}" + (f": {claim['why']}" if claim.get("why") else "")
            + ". Proposed by the language model; it becomes the app's own fit once you keep the structure and its mass is seen here.")


def mass_text(row, fits, chosen):
    """What the mass spectrometer says of the row's structure there: its ion seen and how many of its ions peak together."""
    found, mine = row_fits(row, fits), row_chosen(row, chosen)
    fit = next((fit for fit in found if fit["id"] in mine), None) if mine else (found[0] if found else None)
    if fit is None:
        return "mass not seen here" if mine else ""
    label, mz = fit["pairs"][0] if fit.get("pairs") else (fit["ions"][0], fit["mz"][0])
    together = f"{fit['together']} ions together" if fit["together"] > 1 else "one ion"
    return (f"m/z {mz:.1f} {label} seen, {together}" + (f", {fit['pattern']}" if fit.get("pattern") else "")
            + (" (a reagent's adduct only)" if fit["reagent_adduct"] else ""))


# ---- the table the report prints -------------------------------------------------------------------------------

def integration_table(session, experiment_id) -> dict:
    """The integrated peak table of one run as the viewer shows it, for the report.

    The trace is the one the viewer opens on (the area channel, else the first UV trace), or, when the chemist saved
    an integration only on other traces, one of those (a recorded channel before a wavelength drawn from the array). The integration is the chemist's saved one, else the
    app's. Returns ``{"trace"`` (its label, "254 nm"), ``"channel"`` (its key), ``"edited"``, ``"rows"}``; a row is
    ``{"apex", "start", "end", "area"`` (mAU x s), ``"share"`` (of all peak areas outside the zones; None inside one),
    ``"rule"`` (a key of ``lc_integration.RULES``), ``"by"`` ("chemist" or "app"), ``"zone"``, ``"structure_id"``,
    ``"structure"`` (its name), ``"assigned_by_chemist"``, ``"mass"`` (the viewer's sentence), ``"proposed"`` (the
    language model's claim on the peak that the app has not confirmed, ``proposal``: ``{structure_id, structure,
    mz, adduct, why}``, else None)}``. Matching is kept between calls for the same run, structures and assignments;
    the app's integration once per read of the run.
    """
    run = session.spectrum(experiment_id)
    labels = dict(choices(run))
    key = default_key(run)
    if key is None:
        return {"trace": None, "channel": None, "edited": False, "rows": []}
    saved = session.lc_integrations(experiment_id)
    if key not in saved and saved:   # the chemist integrated only another trace: a recorded channel first, then the array's
        key = min(saved, key=lambda other: (other.startswith("array "), other not in labels, other))
    state = saved.get(key)
    time, signal, _ = trace_of(run, key)
    zones = run["run"].get("zones")
    state = state or automatic(experiment_id, key, run)
    integrated = lc_integration.peaks(time, signal, state, zones)
    structures = session.structures()
    names = {item["id"]: item["name"] for item in structures}
    assigned = session.assignments(experiment_id)
    fits, chosen, _ = kept_matches(experiment_id, run, structures, assigned,
                                float(session.setting("mz_tolerance_da", .3)), session.setting("ms_polarity", "+"))
    told = told_of(assigned)
    timepoint = next((item["timepoint_id"] for item in session.experiments() if item["id"] == experiment_id), None)
    claims, kept = model_claims(session.store, timepoint), {item["id"] for item in structures if item["kept"]}
    found = []
    for row in rows(run["peaks"], integrated):
        peak, identifier = row["peak"], compound(row, fits, chosen, names, told)
        proposed = proposal(row, claims, fits, kept, names, identifier)
        found.append({"apex": peak["apex"], "start": peak["start"], "end": peak["end"], "area": peak["area"],
                      "share": peak["share"], "rule": peak["rule"], "by": peak["by"], "zone": peak["zone"],
                      "structure_id": identifier, "structure": names.get(identifier) if identifier else None,
                      "assigned_by_chemist": identifier in row_chosen(row, chosen), "mass": mass_text(row, fits, chosen),
                      "proposed": {"structure_id": proposed[0], "structure": names[proposed[0]],
                                   **{key: proposed[1][key] for key in ("mz", "adduct", "why")}} if proposed else None})
    return {"trace": labels.get(key, key.replace("array ", "")), "channel": key, "edited": bool(state.get("edited")),
            "rows": found}


def area_shares(table) -> dict:
    """{structure id: summed share of its peaks outside the zones} of an ``integration_table``: for a structure's line."""
    shares = {}
    for row in table["rows"]:
        if row["structure_id"] and row["share"] is not None:
            shares[row["structure_id"]] = shares.get(row["structure_id"], 0.) + row["share"]
    return shares

