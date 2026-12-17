"""Quality before reading: what each spectrum and LC-MS run can be trusted for, said before any result.

How the independent analysts worked: checking quality before reading took them two minutes and
prevented whole classes of error. Their first scripts measured, for every spectrum: the
reference offset against a known line, whether the phase is absorptive, the noise, the digital resolution and the
width of a reference line, whether the 1D spectrum is quantitative, the internal standard's own signals against each
other, and whether the LC-MS run is of this sample.

Analyze already measures nearly all of it where it needs it; this module gathers those measurements into one record
per spectrum (kind ``KIND``, its id the experiment's) and one line, and measures only what nothing else did: the
numbers of the inventory (``numbers``, which the detailed analysis's inventory tool reads too) and a test that a
1D spectrum's tallest line is absorptive (``lobe``). A check that fails says what it makes unreliable. Nothing here
uses a model.
"""
from __future__ import annotations

KIND = "spectrum-quality"
# A negative lobe of this share of the tallest line, beside it: the spectrum is not purely absorptive. A line with a
# phase error of about 27 degrees has a lobe of 6 %, one of 14 degrees 1.5 %: the threshold names an error near 20 degrees.
LOBE = .03
LOBE_POINTS = 60    # how far either side of the line the lobe is looked for
# What a failed check makes unreliable, in the words the line and the report use.
SHIFTS = "the comparison of shifts with predicted and measured values"
AMOUNTS = "the amounts"
SIGNS = "telling CH2 from CH and CH3 by the sign of a cross-peak (the HSQC verdicts that rest on it)"
PEAKS = "the picked peaks and the integrals"
MASSES = "the mass evidence (its ions are clues and lift no verdict)"


def numbers(store, experiment_id) -> dict:
    """What every reading of a spectrum starts from: ``{"ranges": [(high ppm, low ppm, points)] per axis, "step_ppm"
    (of the first axis), "noise", "snr" (the tallest point over the noise)}``. The noise of a 1D spectrum is the
    picker's (``spectral_screen.noise_sd``), of a map the map's own (``consult._arrays``)."""
    import numpy as np

    from . import consult
    from .spectral_screen import noise_sd

    axes, values, noise = consult._arrays(store, experiment_id)
    if len(axes) == 1:
        noise = noise_sd(values) or noise
    return {"ranges": [(float(axis.max()), float(axis.min()), len(axis)) for axis in axes],
            "step_ppm": abs(float(np.median(np.diff(axes[0])))), "noise": float(noise), "snr": float(np.abs(values).max()) / float(noise)}


def lobe(values) -> float:
    """The deepest negative point within ``LOBE_POINTS`` of a 1D spectrum's tallest line, as a share of that line's
    height: near 0 for an absorptive line, large where a dispersive part or a wrong first-order phase pulls one side
    below the baseline. 1 when the spectrum's largest excursion is negative."""
    import numpy as np

    y = np.asarray(values, dtype=float)
    top = int(y.argmax())
    if y[top] <= 0 or -float(y.min()) > float(y[top]):
        return 1.
    return max(-float(y[max(top - LOBE_POINTS, 0):top + LOBE_POINTS + 1].min()), 0.) / float(y[top])


def _caution(text: str, unreliable: str) -> dict:
    return {"text": text, "unreliable": unreliable}


def _processed_reference(store, experiment) -> str:
    """How processing referenced a spectrum the comparison's knowns give no anchor for (``knowns.reference`` reads the
    reaction timepoint's 1H, 13C, COSY and HSQC): "on TMS", "on the residual solvent line", or, for a map moved with
    its tube's 1D spectra, "with the tube's 1D spectra (1H, 13C)" naming an axis left as stored; "" when processing
    referenced nothing. A reference tube's 1H spectrum and every HMBC read "not referenced ... Unreliable" before,
    though their scales had been set."""
    last = (store.list("spectrum-processing", experiment_id=experiment["id"])[-1:] or [{}])[0]
    alignment = (last.get("provenance") or {}).get("alignment") or {}
    isotopes = list(dict.fromkeys(experiment.get("isotopes") or []))
    if "tube" in (alignment.get("status"), alignment.get("by")) and len(isotopes) == 2:
        moved = [isotope for isotope in isotopes if isotope in (alignment.get("offsets_ppm") or {}) or alignment.get("by") == "tube"]
        stored = [isotope for isotope in isotopes if isotope not in moved]
        return (f"with the tube's 1D spectra ({', '.join(moved)})" + (f", {', '.join(stored)} as stored" if stored else "")) if moved else ""
    if last.get("alignment_status") in ("aligned", "reviewed") and last.get("alignment_ppm") is not None:
        return "on TMS" if alignment.get("anchor") == "TMS" else "on the residual solvent line"
    return ""


def _spectrum(store, experiment, reference, scan, tube) -> dict:
    """One spectrum's record: ``{"id", "about": "spectrum", "experiment_id", "sample_id", "name", "checks",
    "cautions": [{"text", "unreliable"}], "line"}``. ``reference``: its entry of ``knowns.reference``; ``scan``: its
    scan of the comparison; ``tube``: its entry of the amounts (1H), each None where there is none."""
    from . import amounts, consult, knowns

    isotopes = list(experiment.get("isotopes") or [])
    try:
        name = knowns._kind(experiment)
    except Exception:   # an experiment the comparison has no name for
        name = "/".join(isotopes) or "spectrum"
    measured = numbers(store, experiment["id"])
    mhz = (experiment.get("axes") or [{}])[0].get("frequency_mhz")
    checks, cautions, said = dict(measured, frequency_mhz=mhz), [], []

    offsets = {isotope: value for isotope, value in ((reference or {}).get("offset_ppm") or {}).items()}
    anchor = (reference or {}).get("anchor")
    checks["reference"] = {"anchor": anchor, "offset_ppm": offsets}
    if anchor and anchor != "none":
        said.append(f"referenced on {anchor} (" + ", ".join(f"{round(value, 3) + 0.:+.3f} ppm {isotope}" for isotope, value in offsets.items()) + ")")
    elif processed := _processed_reference(store, experiment):
        checks["reference"]["anchor"] = processed   # no known of the comparison anchors it, and processing referenced it
        said.append("referenced " + processed)
    else:
        said.append("not referenced: no known compound's line was found")
        cautions.append(_caution("No known compound's line was found to reference on: the shifts are as stored.", SHIFTS))

    if len(isotopes) == 2:
        signs = ((scan or {}).get("parameters") or {}).get("signs")
        checks["phase"] = signs
        if signs == "usable":
            said.append("signs usable")
        elif signs:
            said.append("stored as magnitude" if signs == "magnitude" else "out of phase")
            cautions.append(_caution("The map is stored as magnitude: its cross-peaks have no sign." if signs == "magnitude" else
                                     "The map is out of phase: each cross-peak has a lobe of the other sign beside it.", SIGNS))
    elif isotopes in (["19F"], ["31P"]):
        try:
            from . import fluorine_evidence
            phase = fluorine_evidence.read(store, experiment).get("phase") or {}
        except Exception:   # a 19F or 31P spectrum the reader cannot take: nothing is said of its phase
            phase = {}
        checks["phase"] = phase
        if phase.get("regions_turned") or abs(phase.get("first_order_degrees") or 0.) > 1.:
            said.append("phased by the app from its own lines (as stored it was not absorptive)")
        elif phase:
            said.append("phase fine")
    else:
        _, values, _ = consult._arrays(store, experiment["id"])
        share = lobe(values)
        checks["phase"] = {"lobe": share}
        if share >= LOBE:
            said.append("not absorptive")
            cautions.append(_caution(f"The tallest line has a negative lobe of {share:.0%} of its height beside it: the spectrum is not "
                                     "purely absorptive (phase or baseline).", PEAKS))
        else:
            said.append("phase fine")

    said.append(f"tallest point {measured['snr']:.0f} times the noise" + (f", {measured['step_ppm'] * mhz:.2f} Hz a point" if mhz and len(isotopes) == 1 else ""))
    shape = (tube or {}).get("line_shape")
    if shape:
        checks["line_shape"] = shape
        said.append(f"{shape['width_hz']:.1f} Hz at half height on the {shape['on']} line" + (", shouldered" if shape.get("shoulder") else ""))
        if shape.get("poor"):
            cautions.append(_caution("The lines are broad or shouldered (the tube's field is not homogeneous): window integrals can read "
                                     "low by up to 30 %, and small couplings are not resolved.", AMOUNTS))
    if isotopes == ["1H"]:
        counted = (tube or {}).get("quantitative") or amounts.quantitative(experiment.get("acquisition") or {})
        if counted:
            checks["quantitative"] = counted
            if counted["quantitative"]:
                said.append(f"quantitative (repetition {counted['repetition_s']:.1f} s, {counted['flip_degrees']:.0f}° pulse)")
            else:
                said.append(f"not quantitative: repetition {counted['repetition_s']:.1f} s, {counted['flip_degrees']:.0f}° pulse")
                cautions.append(_caution(counted["text"], AMOUNTS))
        units = ((tube or {}).get("measured") or {}).get("units") or {}
        if len(units) == 2 and units.get("aliphatic"):
            ratio = units["aromatic"] / units["aliphatic"]
            checks["standard_ratio"] = ratio
            said.append(f"the standard's aromatic and aliphatic hydrogens stand {ratio:.2f} to 1")
            if abs(ratio - 1) > amounts.STANDARD_FLAG:
                cautions.append(_caution(f"The standard's own signals disagree (its aromatic hydrogens read {ratio:.2f} times its aliphatic "
                                         "ones: relaxation or overlap), and every amount is measured against it.", AMOUNTS))
    record = {"id": experiment["id"], "about": "spectrum", "experiment_id": experiment["id"], "sample_id": experiment.get("sample_id"),
              "name": name, "checks": checks, "cautions": cautions}
    return dict(record, line=line(name, said, cautions))


def line(name: str, said, cautions) -> str:
    """One spectrum or run in one line: what was checked, then each caution with what it makes unreliable."""
    return f"{name}: " + "; ".join(said) + "." + "".join(f" Caution: {item['text']} Unreliable: {item['unreliable']}." for item in cautions)


def assemble(store, screen=None) -> list[dict]:
    """The quality record of every spectrum of the experiment's samples and of each LC-MS run (``about`` "LC-MS run",
    id ``lcms-<sample>``): from the comparison's ``screen`` (the saved one when None), the amounts and the store."""
    from . import assignments, headless, knowns
    from .providers import load_settings

    if screen is None:
        try:
            screen = assignments.current_screen(store) or {}
        except Exception:   # nothing compared yet
            screen = {}
    scans = {scan.get("experiment_id"): scan for scan in screen.get("scans", [])}
    tubes = {tube.get("experiment_id"): tube for tube in ((store.list("tube-amounts") or [{}])[-1]).get("tubes", [])}
    experiments = [item for item in store.list("experiment") if item.get("role") == "target"]
    references, found = {}, []
    for experiment in experiments:
        sample = experiment.get("sample_id")
        if sample not in references:
            try:
                references[sample] = knowns.reference(store, sample) or {}
            except Exception:   # no comparison of that sample yet
                references[sample] = {}
        try:
            found.append(_spectrum(store, experiment, references[sample].get(experiment["id"]), scans.get(experiment["id"]), tubes.get(experiment["id"])))
        except Exception as error:   # one spectrum that cannot be read leaves the others
            found.append({"id": experiment["id"], "about": "spectrum", "experiment_id": experiment["id"], "sample_id": sample,
                          "name": "/".join(experiment.get("isotopes") or []) or "spectrum", "checks": {}, "cautions": [],
                          "line": f"{'/'.join(experiment.get('isotopes') or []) or 'A spectrum'}: its quality could not be checked ({error})."})
    own = (store.list("analysis") or [{}])[-1].get("sample_id")
    runs = [record for record in [load_settings(store)] + store.list("lcms-run") if record.get("lcms_peaks")]
    for sample in dict.fromkeys(record.get("sample_id") or own for record in runs):
        owner = headless.run_owner(store, sample)
        cautions = [_caution(owner["why"], MASSES)] if owner.get("own") is False else []
        said = ["of this sample" if owner.get("own") else "of another sample" if owner.get("own") is False else
                "whether it is of this sample cannot be told from its files"]
        found.append({"id": f"lcms-{sample}", "about": "LC-MS run", "experiment_id": None, "sample_id": sample, "name": "LC-MS run",
                      "checks": {"own": owner.get("own")}, "cautions": cautions, "line": line("LC-MS run", said, cautions)})
    return found


def keep(store, screen, say) -> list[dict]:
    """Analyze's step: store each record and say its line, so the chemist reads what each spectrum can be trusted for
    above the results."""
    records = assemble(store, screen)
    with store.transaction():
        for record in records:
            store.put(KIND, record)
    for record in records:
        say(record["line"])
    return records
