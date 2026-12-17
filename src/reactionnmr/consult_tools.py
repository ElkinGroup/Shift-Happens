"""The tools that measure the spectra and runs for a model, so that Claude can request data
(Analyze with Claude in two calls): an extracted-ion trace, a 1H region with its integral, what the 2D maps
show at a shift, predicted shifts of a SMILES, an LC-MS component, multiplet fits, hydrogens in a window, upper
bounds, lookups and the rest of ``DETAILED_TOOLS``. ``answer`` runs one by name through a connection of its own to
the experiment; Quick analysis (``consult.quick_second``) runs a reply's requests with it, the detailed
analysis its tool calls. Nothing here is sent anywhere."""
from __future__ import annotations

import atexit
import inspect
import re
import threading


MOST_RESULT = 4000        # characters of one tool's answer
TRACE_SNR = 5.            # a maximum of an extracted-ion trace is given from this many times its scatter
MOST_TRACE_PEAKS = 6
MOST_DETAILED = 30000     # characters of one tool's answer in a detailed analysis: 14,000 split the C-H table of a crowded crude over two prints
MOST_POINTS = 600         # values of one stretch of a spectrum; a wider stretch is given as the largest point of each step
MAP_SNR = 5.              # a maximum of a map is given from this many times the map's noise
MOST_MAXIMA = 40          # maxima of one box of a map, the strongest
CROSS_H, CROSS_C = .05, 3.   # a lookup of a cross-peak takes a maximum this close to the place asked (1H, 13C ppm) unless told
CANDIDATE_H, CANDIDATE_C = .15, 4.   # a candidate's predicted C-H pair: the predictor's usual errors
MOST_PAIRS = 12           # predicted C-H pairs of a candidate looked up in the map
MOST_PIECES = 8           # pieces of a compound that are checked against the spectra
LEAST_PIECE = 4           # heavy atoms a piece needs for a signal of its own worth looking for
MOST_IONS = 30            # ions of one mass spectrum, the tallest
LEAST_ION = .01           # of the tallest ion: smaller ones are not given
ISOTOPE_PEAKS = 5         # M to M+4 of an isotope pattern
APEX_HALF_MIN = .03       # spectra this far either side of an apex are averaged for its isotope pattern
MOST_DIFFERENCES = 60     # mass differences of one run that are given
MOST_PAIRS = 40           # pairs of lines that share a spacing
SAME_PEAK_MIN = .05       # a UV peak this near the time given is the calibrant meant
MOST_FORMS = 4            # stereo forms of a structure that leaves its stereo open, each predicted
EDGE_POINTS = 3           # points at each end of a window through which the "ends" baseline runs
ALIGN_PPM = .1            # how far a reference line may stand from this vial's in a sibling vial (the medium moves it)
ALIGN_SNR = 20.           # the reference line a vial is aligned on stands this many times above the noise
ALIGN_SHARE = .3          # and at least this share of this vial's own line, in units of each spectrum's noise
# What two components of one run can differ by, beside a unit of the flask: (words, mass).
COMMON_DIFFERENCES = (("2 H", 2.0157), ("CH2", 14.0157), ("O", 15.9949), ("H2O", 18.0106),
                      ("Na in place of H: one compound read from two adducts", 21.9819), ("CO", 27.9949), ("C2H4", 28.0313),
                      ("CH2O", 30.0106), ("C2H2O, an acetyl group in place of H", 42.0106), ("CO2", 43.9898),
                      ("C5H8O2, a Boc group in place of H", 100.0524))

LAST_TURN = "No more data can be requested. Reply now with the JSON asked for, from what you have."
# The same data by copy and paste: the reply asks in JSON, the app answers in the next question to paste.
def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


TOOLS = [
    {"name": "extract_ion_trace", "strict": True, "eager_input_streaming": True,
     "description": "The extracted-ion chromatogram of one m/z (within the run's tolerance) in one timepoint's LC-MS run: "
                    "the times of its peaks with their signal-to-noise. Use it to see whether a mass has a clear peak, "
                    "where it elutes and whether it elutes twice (isomers).",
     "input_schema": _schema({"timepoint": {"type": "string", "description": "The timepoint label, such as T1."},
                              "mz": {"type": "number"},
                              "polarity": {"type": "string", "enum": ["+", "-"]}}, ["timepoint", "mz", "polarity"])},
    {"name": "zoom_1h", "strict": True, "eager_input_streaming": True,
     "description": "The picked peaks of a 1H spectrum between two shifts, with the compounds they are assigned to, and the "
                    "region's integral (in hydrogens of the reference compound when amounts were measured).",
     "input_schema": _schema({"spectrum": {"type": "string", "description": "The spectrum label, such as S1."},
                              "low_ppm": {"type": "number"}, "high_ppm": {"type": "number"}}, ["spectrum", "low_ppm", "high_ppm"])},
    {"name": "map_partners", "strict": True, "eager_input_streaming": True,
     "description": "What a 1D spectrum shows at one shift and what every COSY, HSQC and HMBC (1H-13C or 1H-15N) of the same timepoint shows "
                    "there: cross-peak partners with their signal-to-noise, read from the maps themselves.",
     "input_schema": _schema({"spectrum": {"type": "string", "description": "A 1D spectrum's label, such as S1 or S2."},
                              "ppm": {"type": "number"}}, ["spectrum", "ppm"])},
    {"name": "predict_shifts", "strict": True, "eager_input_streaming": True,
     "description": "The 1H and 13C shifts the app's predictor gives a structure, in the solvent of the spectra. Pass multiple semicolon-separated SMILES ('SMILES1; SMILES2; ...') to batch them in one call.",
     "input_schema": _schema({"smiles": {"type": "string"}}, ["smiles"])},
    {"name": "component_spectrum", "strict": True, "eager_input_streaming": True,
     "description": "The LC-MS component nearest a retention time: its ions with their signal-to-noise, isotope pattern, "
                    "fragments, UV share and absorption maximum.",
     "input_schema": _schema({"timepoint": {"type": "string", "description": "The timepoint label, such as T1."},
                              "retention_time_min": {"type": "number"}}, ["timepoint", "retention_time_min"])},
]


def _spectrum(data: dict, label: str) -> dict:
    spectrum = next((item for item in data["spectra"] if item["label"] == str(label).strip()), None)
    if spectrum is None:
        raise ValueError(f"No spectrum {label}; the spectra are {', '.join(item['label'] for item in data['spectra']) or 'none'}.")
    return spectrum


def _analyzed_spectra(store, data: dict) -> list:
    """The packet's spectra of the analyzed sample. Timepoints are numbered in the store's order of experiments, so the
    first spectrum listed can be another tube's (a nitrosation crude analyzed at T2 was assigned against T1's maps)."""
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    return [item for item in data["spectra"] if store.get("experiment", item["experiment_id"]).get("sample_id", own) == own]


def _run(data: dict, timepoint: str) -> dict:
    wanted = str(timepoint).split()[0]
    run = next((item for item in data["lcms"] if item["timepoint"].split()[0] == wanted), None)
    if run is None:
        raise ValueError(f"No LC-MS run of {timepoint}; the runs are of {', '.join(item['timepoint'] for item in data['lcms']) or 'no timepoint'}.")
    return run


def _saved(store, run: dict) -> dict:
    """The saved run behind one of the packet's runs, as ``lcms.saved_run`` gives it (detectors included)."""
    from .lcms import saved_run
    from .providers import load_settings

    for record in [load_settings(store)] + store.list("lcms-run"):
        if record.get("lcms_peaks") and list(record["lcms_peaks"]) == run["raw"]:
            return saved_run(record, store.read_artifact(record["lcms_traces"]) if record.get("lcms_traces") else None)
    raise ValueError("This run was kept without its traces.")


def extract_ion_trace(store, data, timepoint, mz, polarity) -> str:
    from .lcms import ion_trace

    run = _run(data, timepoint)
    detectors = [item for item in _saved(store, run)["detectors"] if item["kind"] == "MS"
                 and (item.get("polarity") in (None, polarity))]
    if not detectors:
        return f"No {polarity} mode mass signal was kept for {run['timepoint']}."
    lines = []
    for detector in detectors:
        times, signal = ion_trace(detector, float(mz), run["tolerance_da"])
        peaks = [f"{when:.2f} min (S/N {snr:.0f}, area {area:.3g})" for when, snr, area in _trace_peaks(times, signal)]
        lines.append(f"m/z {float(mz):.1f}{polarity} in {run['timepoint']} ({detector.get('name', 'MS')}): "
                     + (", ".join(peaks) if peaks else f"no peak above S/N {TRACE_SNR:g}"))
    return "\n".join(lines)


def _trace_peaks(times, signal) -> list[tuple[float, float, float]]:
    """(time, signal-to-noise, area) of the peaks of one extracted-ion trace, at most ``MOST_TRACE_PEAKS``, by time.
    The area is taken over twice the width at half height either side of the apex, above a straight line between
    the two ends; it compares one ion between peaks and between runs of one method, and measures no amount."""
    import numpy as np
    from scipy.signal import find_peaks

    times, signal = np.asarray(times, dtype=float), np.asarray(signal, dtype=float)
    steps = np.abs(np.diff(signal))
    # a trace that is zero most of the time has no median step: its scatter is then the size of its lone counts, so
    # that single counts here and there are not read as peaks hundreds of times the noise
    scatter = float(np.median(steps) or (np.median(steps[steps > 0]) if (steps > 0).any() else 1.)) / .6745
    found, shape = find_peaks(signal, prominence=TRACE_SNR * scatter, width=1)
    made = []
    for index, left, right in zip(found, shape["left_ips"], shape["right_ips"]):
        low, high = max(int(index - 2 * (index - left)), 0), min(int(np.ceil(index + 2 * (right - index))), len(signal) - 1)
        line = np.interp(times[low:high + 1], [times[low], times[high]], [signal[low], signal[high]])
        area = float(np.trapezoid(signal[low:high + 1] - line, times[low:high + 1]))
        made.append((float(times[index]), float(signal[index] / scatter), max(area, 0.)))   # a ripple on a larger peak's tail has none
    return sorted(sorted(made, key=lambda peak: -peak[1])[:MOST_TRACE_PEAKS])


def zoom_1h(store, data, spectrum, low_ppm, high_ppm) -> str:
    from . import consult
    from .processed_spectra import effective_experiment

    found = _spectrum(data, spectrum)
    if found["isotopes"] != ["1H"]:
        raise ValueError(f"{spectrum} is not a 1H spectrum.")
    low, high = sorted((float(low_ppm), float(high_ppm)))
    peaks = [peak for peak in found["peaks"] if low <= peak["ppm"] <= high]
    experiment = effective_experiment(store, store.get("experiment", found["experiment_id"]))
    counted = consult._hydrogens(store, experiment, {item["id"]: item["label"] for item in data["listed"]})
    area = f"; integral {counted[0](low, high):.3g} ({counted[1]})" if counted else ""
    return (f"{spectrum} 1H, {low:.3f} to {high:.3f} ppm: {len(peaks)} picked peak{'' if len(peaks) == 1 else 's'}{area}\n"
            + "\n".join(peak["text"] + (" -> " + ", ".join(peak["assigned"]) if peak["assigned"] else "") for peak in peaks))


def map_partners(store, data, spectrum, ppm) -> str:
    from . import consult

    own, said = consult._measured_there(store, data, _spectrum(data, spectrum), float(ppm))
    return "\n".join(own + said) or f"No map or spectrum reading at {float(ppm):.3f} in {spectrum}."


def _misses(molecule, rows) -> str:
    """The expected miss of each predicted 1H shift (``shift_error``, by the carbon its proton sits on), in the order
    of ``rows``; "" when the structure is not given with its atoms."""
    from rdkit import Chem

    from .shift_error import within
    mol = Chem.MolFromMolBlock((molecule or {}).get("molblock") or "", removeHs=False) if molecule else None
    ids = (molecule or {}).get("atom_ids") or []
    if mol is None or len(ids) != mol.GetNumAtoms():
        return ""
    place = {atom_id: index for index, atom_id in enumerate(ids)}
    said = []
    for row in rows:
        parent = str((row.get("atom_ids") or [""])[0]).split(":")[0]
        if parent not in place:
            return ""
        said.append(f"{within(mol.GetAtomWithIdx(place[parent])):.2f}")
    return ", ".join(said)


def predict_shifts(store, data, smiles) -> str:
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

    from . import consult
    from .processing import normalize_solvent

    predict = consult._predictor()
    if predict is None:
        return "No shift prediction is available on this computer."
    solvent = normalize_solvent(next((item["solvent"] for item in data["spectra"]), "chloroform"))
    if isinstance(smiles, str) and any(sep in smiles for sep in (";", "\n")):
        parts = [s.strip() for s in re.split(r"[;\n]+", smiles) if s.strip()]
        if len(parts) > 1:
            smiles = parts
    if isinstance(smiles, (list, tuple)):
        batch = [str(s) for s in smiles if s]
        if batch:
            try:
                predict(list(dict.fromkeys(batch)), solvent)
            except Exception:
                pass
        return "\n\n".join(f"[{s}]\n{predict_shifts(store, data, s)}" for s in batch)

    def shown(text):
        """(the predicted shifts of one structure in words or None, why it could not be predicted)."""
        answer = predict([text], solvent) or {}
        entry = next(iter((answer.get("predicted") or {}).values()), None)
        if entry is None:
            return None, str(next(iter((answer.get("failed") or {}).values()), "") or "")
        resonances = entry["source"]["bundle"]["resonances"]
        said = "\n".join(f"{isotope} ({solvent}): " + ", ".join(f"{row['shift_ppm']:.2f}" for row in resonances.get(isotope, []))
                          for isotope in ("1H", "13C") if resonances.get(isotope))
        misses = _misses(entry.get("molecule"), resonances.get("1H", []))
        return said + (f"\n  each 1H shift above misses the measured one by less than, 9 in 10 times: {misses}" if misses else ""), ""

    said, why = shown(smiles)
    if said:
        return said
    # The predictor builds a geometry and will not guess a double bond's or a centre's stereo: a structure that leaves
    # it open (an enaminone written without E or Z) was refused, and the run had no shifts to check it against.
    mol = Chem.MolFromSmiles(str(smiles))
    forms = [Chem.MolToSmiles(form) for form in EnumerateStereoisomers(mol, options=StereoEnumerationOptions(
        onlyUnassigned=True, maxIsomers=MOST_FORMS))] if mol is not None else []
    if forms and forms != [Chem.MolToSmiles(mol)]:
        parts = [f"{form}:\n{got}" for form in forms for got, _ in [shown(form)] if got]
        if parts:
            return ("The structure leaves its stereo open (a double bond without E or Z, or a centre); the predictor needs it, so each "
                    f"form is predicted{f', the first {MOST_FORMS}' if len(forms) == MOST_FORMS else ''}:\n" + "\n".join(parts))
    return f"The predictor could not predict {smiles}" + (f": {why}" if why else ".")


def component_spectrum(store, data, timepoint, retention_time_min) -> str:
    from . import consult

    run = _run(data, timepoint)
    parts = next((item["components"] for item in consult._components(store, data) if item["timepoint"] == run["timepoint"]), [])
    if not parts:
        return f"No components were read for {run['timepoint']}."
    part = min(parts, key=lambda item: abs(item["retention_time_min"] - float(retention_time_min)))
    elements = data.get("elements") or ["C", "H", "N", "O"]
    def ion(item):   # {"mz", "polarity", "snr", ...} as lcms.components gives it (a list [m/z, mode, S/N] read too)
        mz, mode, snr = (item.get("mz"), item.get("polarity") or "", item.get("snr")) if isinstance(item, dict) else tuple(item[:3])
        return f"{mz:.1f}{mode}" + (f" (S/N {snr:.0f})" if snr is not None else "")

    ions = ", ".join(ion(item) for item in (part.get("ions") or [])[:20])
    return (consult._component_line(part, elements, run["tolerance_da"])
            + (f"\nions: {ions}" if ions else "") + (" · background" if part.get("background") else "")
            + (f" · a common contaminant: {part['contaminant']}" if part.get("contaminant") else ""))


# ---- the detailed analysis's tools: the data itself, as the analysts read it with scripts ------------------------
def _reference(store, found) -> str:
    """How a spectrum's shifts are given here, in words: as stored, with the offset the app's comparison adds."""
    entry = _reference_entry(store, found)
    offsets = {isotope: value for isotope, value in (entry.get("offset_ppm") or {}).items() if value}
    if not offsets:
        return "shifts as stored (the app found no reference offset)"
    return ("shifts as stored; the app's comparison adds " + ", ".join(f"{value:+.3f} ppm ({isotope})" for isotope, value in offsets.items())
            + f" to put {entry.get('anchor') or 'its anchor'} on its measured shifts")


def _reference_entry(store, found) -> dict:
    """The app's reference offset of one spectrum (``knowns.reference``): ``{"offset_ppm": {isotope: ppm}, "anchor"}``,
    {} where it found none."""
    from . import consult

    experiment = store.get("experiment", found["experiment_id"])
    key = (str(store.path), store.revision, experiment.get("sample_id"))
    if key not in _REFERENCES:
        _REFERENCES.clear()   # one experiment at a time
        _REFERENCES[key] = consult._produced("knowns", "reference", store, experiment.get("sample_id")) or {}
    return _REFERENCES[key].get(found["experiment_id"]) or {}


_REFERENCES: dict = {}


def _trace(store, found, residual=False):
    """(shift ascending, values, noise, MHz) of a 1D spectrum; ``residual``: what the conditioning left of it. The
    noise is the picker's (``spectral_screen.noise_sd``: the quietest stretches, trend removed)."""
    import numpy as np

    from . import consult
    from .spectral_screen import noise_sd

    if len(found["isotopes"]) != 1:
        raise ValueError(f"{found['label']} is a map: read it with read_map.")
    axes, values, _ = consult._arrays(store, found["experiment_id"])
    x, y, noise = axes[0], values, noise_sd(values)
    if residual:
        from . import conditioning
        from .processed_spectra import effective_experiment
        if found["isotopes"][0] not in ("1H", "13C"):
            raise ValueError("The medium is subtracted from 1H and 13C spectra only.")
        experiment = effective_experiment(store, store.get("experiment", found["experiment_id"]))
        result = conditioning.condition_spectrum(store, x, y, experiment, conditioning.inputs(store, experiment))
        x, y, noise = result["axis"], result["residual"], result["noise"]
    order = np.argsort(x)
    return np.asarray(x, dtype=float)[order], np.asarray(y, dtype=float)[order], float(noise) or 1., found.get("frequency_mhz")


def _stretch(x, low_ppm, high_ppm, label):
    """(low, high, first index, last index) of a stretch of an ascending axis; too few points raise."""
    import numpy as np

    low, high = sorted((float(low_ppm), float(high_ppm)))
    first, last = (int(index) for index in np.searchsorted(x, [low, high]))
    if last - first < 2:
        raise ValueError(f"{label} has no points between {low:g} and {high:g} ppm; it runs from {x[0]:.2f} to {x[-1]:.2f} ppm.")
    return low, high, first, last


def _values(x, y, mhz) -> str:
    """A stretch of a spectrum in words: its points from high shift to low, in units of the noise. Past
    ``MOST_POINTS`` each value is the largest of a step's points, so no line is lost."""
    import numpy as np

    xs, ys = x[::-1], y[::-1]
    step = abs(float(np.median(np.diff(x))))
    per = int(np.ceil(len(xs) / MOST_POINTS))
    top = int(np.abs(ys).argmax())
    said = (f"{len(xs)} points {step:.5f} ppm apart" + (f" ({step * mhz:.2f} Hz)" if mhz else "")
            + f"; the tallest is {ys[top]:.0f} at {xs[top]:.4f} ppm.")
    if per > 1:   # the largest point of each step
        pieces = [ys[start:start + per] for start in range(0, len(ys), per)]
        ys = np.array([piece[np.abs(piece).argmax()] for piece in pieces])
        said += (f"\nEach value below is the largest of {per} neighboring points, one step being {per * step:.5f} ppm: narrow the "
                 f"window to under {MOST_POINTS * step:.2f} ppm to see every point.")
    return (said + f"\nFrom {xs[0]:.4f} ppm down, one value per step:\n"
            + " ".join(f"{value:.0f}" if abs(value) >= 100 else f"{value:.1f}" for value in ys))


def inventory(store, data) -> str:
    import numpy as np

    from . import consult, knowns, quality

    lines = ["SPECTRA"]
    for found in data["spectra"]:
        measured = quality.numbers(store, found["experiment_id"])   # the noise the other tools give a spectrum's values in
        experiment = store.get("experiment", found["experiment_id"])
        ranges = "; ".join(f"{isotope} {high:.2f} to {low:.2f} ppm in {points} points"
                           for isotope, (high, low, points) in zip(found["isotopes"], measured["ranges"]))
        mhz = found.get("frequency_mhz")
        said = [f"{found['label']}: {found['kind']}" + (f", {mhz:.0f} MHz" if mhz else "") + f", {found['solvent']}, timepoint {found['timepoint']}",
                ranges + (f" ({measured['step_ppm'] * mhz:.2f} Hz a point)" if mhz and len(measured["ranges"]) == 1 else ""),
                f"tallest point {measured['snr']:.0f} times the noise", _reference(store, found)]
        checked = store.list(quality.KIND, id=found["experiment_id"])   # the app's own quality line, when Analyze has made it
        if checked:
            said.append("the app's quality check: " + checked[-1]["line"].split(": ", 1)[-1])
        made = experiment.get("processing") or {}
        said += [f"{key.replace('_', ' ')} {made[key]}" for key in ("pulse_program", "line_broadening_hz", "phasing", "source") if made.get(key)]
        try:
            reach = knowns.reach(store, found["experiment_id"])
        except Exception:   # nothing compared yet
            reach = None
        if reach and reach.get("sentence"):
            said.append(reach["sentence"])
        lines.append("; ".join(said))
    if not data["spectra"]:
        lines.append("none")
    lines.append("LC-MS RUNS")
    for run in data["lcms"]:
        try:
            saved = _saved(store, run)
        except ValueError as error:
            lines.append(f"{run['timepoint']}: {error}")
            continue
        said = [f"{run['timepoint']}: {len(run['peaks'])} peaks read"]
        for detector in saved["detectors"]:
            if detector["kind"] == "MS":
                labels = np.asarray(detector["labels"], dtype=float)
                said.append(f"MS {detector.get('polarity') or ''} m/z {labels.min():.0f} to {labels.max():.0f}, "
                            f"{detector['time_min'][0]:.2f} to {detector['time_min'][-1]:.2f} min in {len(detector['time_min'])} spectra")
        array = saved.get("array")
        if array is not None:
            said.append(f"diode array {array['labels'].min():.0f} to {array['labels'].max():.0f} nm in {len(array['time_min'])} spectra")
        delay = (saved.get("run") or {}).get("delay_min")
        if delay is not None:
            said.append(f"the MS detector reads {delay:+.3f} min after the UV ({(saved['run'].get('delay_from') or 'found by the app')})")
        said.append(f"m/z tolerance {run['tolerance_da']:g}")
        lines.append("; ".join(said))
    if not data["lcms"]:
        lines.append("none")
    others = _siblings(store)
    screen = consult._screen_lines(store)
    if others or screen:
        lines += ["THE SCREEN THIS REACTION IS ONE OF"] + screen
        if others:
            lines.append("Other samples of this batch (fractions, washes, duplicates, control vials) whose data the sibling tool "
                         "reads: " + ", ".join(others))
    return "\n".join(lines)


def read_trace(store, data, spectrum, low_ppm, high_ppm, residual) -> str:
    found = _spectrum(data, spectrum)
    x, y, noise, mhz = _trace(store, found, bool(residual))
    low, high, first, last = _stretch(x, low_ppm, high_ppm, spectrum)
    return (f"{spectrum} {found['kind']}{', what is left after the medium was subtracted' if residual else ''}, {high:.4f} to {low:.4f} ppm; "
            f"{_reference(store, found)}. Values in units of the noise (one standard deviation). "
            + _values(x[first:last], y[first:last] / noise, mhz))


def difference(store, data, spectrum, minus, scale, shift_ppm, low_ppm, high_ppm) -> str:
    import numpy as np

    found, other = _spectrum(data, spectrum), _spectrum(data, minus)
    if found["isotopes"] != other["isotopes"]:
        raise ValueError(f"{spectrum} is a {found['kind']} spectrum and {minus} a {other['kind']} spectrum.")
    x, y, noise, mhz = _trace(store, found)
    other_x, other_y, other_noise, _ = _trace(store, other)
    low, high, first, last = _stretch(x, low_ppm, high_ppm, spectrum)
    left = y[first:last] - float(scale) * np.interp(x[first:last], other_x + float(shift_ppm), other_y)
    both = float(np.hypot(noise, float(scale) * other_noise))
    return (f"{spectrum} minus {float(scale):g} times {minus} (moved by {float(shift_ppm):+.4f} ppm), {high:.4f} to {low:.4f} ppm. "
            f"Values in units of the noise of the difference. " + _values(x[first:last], left / both, mhz))


def _window_area(x, flat, first, last, low, high, baseline) -> float:
    """One window's integral over a flattened spectrum, by the baseline named ("local", "flat" or "ends")."""
    import numpy as np

    from . import amounts

    if baseline == "ends":   # a broad line on another's slope: the line through the window's own two ends
        edge = min(EDGE_POINTS, (last - first) // 2)
        line = np.interp(x[first:last], [x[first:first + edge].mean(), x[last - edge:last].mean()],
                         [flat[first:first + edge].mean(), flat[last - edge:last].mean()])
        return float(np.trapezoid(flat[first:last] - line, x[first:last]))
    return amounts.local_integral(x, flat, low, high) if baseline == "local" else amounts.integral(x, flat, low, high)


BASELINES = {"local": "a straight line through the stretches just outside each window",
             "ends": "a straight line through each window's own two ends (for a broad line on another's slope; it cuts the line's own feet)",
             "flat": "one straight line through the two quietest stretches of the spectrum"}


def window_areas(x, y, noise, windows, baseline, label="the spectrum") -> list[tuple[float, float, float, float]]:
    """(low, high, area, what the noise alone gives of it) of each window (``{"low_ppm", "high_ppm"}`` or a pair) of a
    1D spectrum on an ascending axis, by the baseline named (``BASELINES``). The integrate and amount tools and the
    Analysis's code helper (``analysis_helper``) all integrate here, so their numbers agree."""
    import numpy as np

    from . import amounts

    if baseline not in BASELINES:
        raise ValueError('baseline is "local", "flat" or "ends".')
    _, flat, _ = amounts.baseline(x, y)
    step = abs(float(np.median(np.diff(x))))
    found = []
    for window in windows:
        if isinstance(window, (list, tuple)) and len(window) == 2:   # a bare pair, as pass 1 of Quick analysis writes it
            window = {"low_ppm": min(window), "high_ppm": max(window)}
        low, high, first, last = _stretch(x, window["low_ppm"], window["high_ppm"], label)
        found.append((low, high, _window_area(x, flat, first, last, low, high, baseline), noise * step * (last - first) ** .5))
    return found


def per_standard(x, y, noise, standard, windows, baseline, label="the spectrum") -> tuple[float, list[tuple]]:
    """(the standard's area per hydrogen, [(low, high, hydrogens, mol per mol of the standard, its ±)]) of 1H windows:
    the division by hydrogen counts done here. ``standard`` and each window: ``{"low_ppm", "high_ppm", "hydrogens"}``."""
    import numpy as np

    for window in [standard, *windows]:
        if float(window["hydrogens"]) <= 0:
            raise ValueError("hydrogens is the number of hydrogens the window holds of one molecule: more than 0.")
    (low, high, area, sd), *rest = window_areas(x, y, noise, [standard, *windows], baseline, label)
    unit, unit_sd = area / float(standard["hydrogens"]), sd / float(standard["hydrogens"])
    if unit <= 0:
        raise ValueError("The standard's window holds no signal.")
    found = []
    for window, (low, high, area, sd) in zip(windows, rest):
        hydrogens = float(window["hydrogens"])
        value, value_sd = area / hydrogens, sd / hydrogens
        found.append((low, high, hydrogens, value / unit,
                      abs(value / unit) * float(np.hypot(value_sd / value if value else 0., unit_sd / unit))))
    return unit, found


def amount(store, data, spectrum, standard, windows, baseline, residual=False) -> str:
    import numpy as np

    found = _spectrum(data, spectrum)
    x, y, noise, _ = _trace(store, found, bool(residual))
    _, measured = per_standard(x, y, noise, standard, windows, baseline, spectrum)
    low, high = sorted((float(standard["low_ppm"]), float(standard["high_ppm"])))
    lines = [f"{spectrum} {found['kind']}{', what is left after the medium was subtracted' if residual else ''}: mol per mol of the standard, "
             f"its window {high:.4f} to {low:.4f} ppm taken as {float(standard['hydrogens']):g} H; baseline: {BASELINES[baseline]}; ± is what the noise alone gives"]
    values = []
    for low, high, hydrogens, value, sd in measured:
        values.append(value)
        lines.append(f"{high:.4f} to {low:.4f} ppm as {hydrogens:g} H: {value:.4f} ± {sd:.4f}")
    if len(values) > 1:
        lines.append(f"If these windows are one compound: {min(values):.3f} to {max(values):.3f}, median {float(np.median(values)):.3f}. "
                     "Windows that disagree by more than their ± hold something else as well, or less than was counted.")
    return "\n".join(lines)


def integrate(store, data, spectrum, windows, baseline, residual=False) -> str:
    from . import amounts, consult
    from .processed_spectra import effective_experiment

    found = _spectrum(data, spectrum)
    x, y, noise, mhz = _trace(store, found, bool(residual))
    quiet = amounts.baseline(x, y)[2]
    areas = window_areas(x, y, noise, windows, baseline, spectrum)
    if not areas or not areas[0][2]:
        raise ValueError("Give at least one window; the first, which is set to 1, must hold signal.")
    unit, counted = areas[0][2], None
    if found["isotopes"] == ["1H"] and not residual and baseline != "ends":
        experiment = effective_experiment(store, store.get("experiment", found["experiment_id"]))
        counted = consult._hydrogens(store, experiment, {item["id"]: item["label"] for item in data["listed"]})
    lines = [f"{spectrum} {found['kind']}{', what is left after the medium was subtracted,' if residual else ''} integrals with the first window = 1; baseline: "
             + BASELINES[baseline] + (" (" + " and ".join(f"{a:.2f} to {b:.2f} ppm" for a, b in quiet) + ")" if baseline == "flat" else "")
             + "; ± is what the noise alone gives" + (f"; H: {counted[1]}, by the app's amounts" if counted else "")
             + (f". The first window's area is {unit / noise * mhz:.1f} in units of the noise times Hz, the unit of fit_lines' areas"
                if mhz else "")]
    lines += [f"{high:.4f} to {low:.4f} ppm: {area / unit:.4f} ± {abs(sd / unit):.4f}" + (f" ({counted[0](low, high):.3g} H)" if counted else "")
              for low, high, area, sd in areas]
    return "\n".join(lines)


_PICTURE = threading.local()   # the picture the view tool drew in this thread's last request, for the run to hand on as an image


def take_picture() -> bytes | None:
    """The PNG the last ``view`` request of this thread drew, once: the run sends it back beside the tool's words."""
    found, _PICTURE.png = getattr(_PICTURE, "png", None), None
    return found


def view(store, data, spectrum, low_ppm, high_ppm, f1_low_ppm=None, f1_high_ppm=None, scale=None) -> str:
    import numpy as np

    from . import consult, spectrum_view

    found = _spectrum(data, spectrum)
    low, high = sorted((float(low_ppm), float(high_ppm)))
    if len(found["isotopes"]) == 2:
        if f1_low_ppm is None or f1_high_ppm is None:
            raise ValueError(f"{spectrum} is a map: give f1_low_ppm and f1_high_ppm, the window on its {found['isotopes'][1]} axis.")
        (x, y), values, noise = consult._arrays(store, found["experiment_id"])
        low1, high1 = sorted((float(f1_low_ppm), float(f1_high_ppm)))
        if not ((x >= low) & (x <= high)).any() or not ((y >= low1) & (y <= high1)).any():
            raise ValueError(f"{spectrum} has no points in that box; it runs {x.max():.2f} to {x.min():.2f} by {y.max():.2f} to {y.min():.2f} ppm.")
        peaks = [(peak["ppm"], peak["ppm2"], f"{peak['ppm']:.2f}/{peak['ppm2']:.1f}" + (" " + ",".join(peak["assigned"]) if peak.get("assigned") else ""))
                 for peak in found["peaks"] if peak.get("ppm2") is not None]
        _PICTURE.png = spectrum_view.map_png(x, y, values, noise, (low, high, low1, high1),
                                             f"{spectrum} {found['kind']}, {found['isotopes'][0]} {high:.2f} to {low:.2f} by {found['isotopes'][1]} "
                                             f"{high1:.1f} to {low1:.1f} ppm.", peaks, found["isotopes"])
        inside = sum(low <= peak[0] <= high and low1 <= peak[1] <= high1 for peak in peaks)
        return (f"A picture of {spectrum} {found['kind']}, {high:.2f} to {low:.2f} by {high1:.1f} to {low1:.1f} ppm, follows: contours with the "
                f"app's {inside} picked cross-peak{'' if inside == 1 else 's'} there as red crosses. read_map gives the numbers.")
    x, y, noise, mhz = _trace(store, found)
    low, high, first, last = _stretch(x, low, high, spectrum)
    peaks = [(peak["ppm"], f"{peak['ppm']:.3f}" + (" " + ",".join(peak["assigned"]) if peak.get("assigned") else ""))
             for peak in found["peaks"] if low <= peak["ppm"] <= high]
    signals = []
    if found["isotopes"] == ["1H"]:
        table = consult._produced("signal_table", "table", store, (store.list("analysis") or [{}])[-1].get("sample_id")) or {}
        for one in table.get("spectra") or []:
            for item in one.get("items") or []:
                span = sorted(item.get("range_ppm") or [item["ppm"], item["ppm"]])
                if span[1] >= low and span[0] <= high:
                    signals.append((span[0], span[1], f"{item['id']} {item.get('multiplicity') or ''}"
                                    + (f" {item['hydrogens']:.2g} H" if item.get("hydrogens") is not None else "")))
    times = float(scale) if scale else 1.
    tallest = float(np.max(y[first:last]) / noise)
    _PICTURE.png = spectrum_view.trace_png(x, y, noise, low, high, f"{spectrum} {found['kind']}, {high:.3f} to {low:.3f} ppm; tallest point "
                                           f"{tallest:.0f} times the noise.", peaks, signals, times)
    return (f"A picture of {spectrum} {found['kind']}, {high:.3f} to {low:.3f} ppm, follows (tallest point {tallest:.0f} times the noise"
            + (f", vertical scale times {times:g}" if times != 1 else "") + f"): the trace, the app's {len(peaks)} picked peak{'' if len(peaks) == 1 else 's'} "
            f"as red ticks and its {len(signals)} multiplet{'' if len(signals) == 1 else 's'} as blue brackets. Give scale (for example 20) to see "
            "small signals beside tall ones. read_trace, pick_window and integrate give the numbers.")


def pick_window(store, data, spectrum, low_ppm, high_ppm, snr) -> str:
    import numpy as np
    from scipy.signal import find_peaks

    found = _spectrum(data, spectrum)
    x, y, noise, mhz = _trace(store, found)
    low, high, first, last = _stretch(x, low_ppm, high_ppm, spectrum)
    floor = max(float(snr), 3.)
    level = float(np.median(y[first:last]))
    tops, shape = find_peaks(y[first:last], height=level + floor * noise, prominence=floor * noise / 2)
    order = np.argsort(-x[first:last][tops])
    lines = [f"{spectrum} {found['kind']}, {high:.4f} to {low:.4f} ppm, picked again here: {len(tops)} maxima at {floor:g} times the noise or more "
             "above the window's level (the app's own list keeps fewer: list_peaks). Position, height over the noise"
             + (", distance to the next in Hz" if mhz else "")]
    previous = None
    for index in order[:MOST_POINTS // 4]:
        at, height = float(x[first:last][tops[index]]), float((shape["peak_heights"][index] - level) / noise)
        lines.append(f"{at:.4f} ppm: {height:.1f}" + (f"; {(previous - at) * mhz:.2f} Hz" if mhz and previous is not None else ""))
        previous = at
    return "\n".join(lines)


def fit_lines(store, data, spectrum, low_ppm, high_ppm, snr=None) -> str:
    from . import deconvolution

    found = _spectrum(data, spectrum)
    x, y, noise, mhz = _trace(store, found)
    low, high, first, last = _stretch(x, low_ppm, high_ppm, spectrum)
    if last - first < 32:
        raise ValueError("Line fitting needs at least 32 points: widen the window.")
    fitted = deconvolution.fit_lines(x, y, mhz, window=(x[first], x[last - 1]), **({"snr": max(float(snr), 3.)} if snr else {}))
    found_lines = sorted(fitted["lines"], key=lambda line: -line["ppm"])
    total = sum(line["area"] for line in found_lines) or 1.
    # heights and areas in the noise of the whole spectrum, as read_trace and integrate give theirs: the fit's own noise
    # is that of its window, so its numbers could not be compared from one window to the next
    lines = [f"{spectrum} {found['kind']}, {high:.4f} to {low:.4f} ppm: {len(found_lines)} Lorentzian lines fitted; "
             f"{100 * fitted['residual_fraction']:.0f}% of the signal above the threshold is not reproduced by them. Heights in "
             "units of the spectrum's noise (read_trace's)" + ("; areas in units of that noise times Hz, the same in every window "
                                                                "of this spectrum and in integrate" if mhz else "")]
    lines += [f"{line['ppm']:.4f} ppm" + (f" ({line['ppm'] * mhz:.2f} Hz)" if mhz else "")
              + (f": width {line['width_hz']:.2f} Hz" if line.get("width_hz") else f": width {line['width_ppm']:.5f} ppm")
              + f", {100 * line['area'] / total:.1f}% of the fitted area, {line['height'] / noise:.0f} times the noise"
              + (f", area {line['area'] / noise * mhz:.1f}" if mhz else "") for line in found_lines]
    if mhz and len(found_lines) > 1:
        lines.append("Spacings between neighbors, Hz: " + ", ".join(
            f"{(first_line['ppm'] - second['ppm']) * mhz:.2f}" for first_line, second in zip(found_lines, found_lines[1:])))
    return "\n".join(lines)


FIT_SECONDS = 60.         # the most one fit_multiplet request may take, its models in turn; the searches stop by count well before (median 3 s)
FIT_HZ = 150.             # the widest stretch one multiplet fit takes
MOST_COUPLINGS = 5        # couplings of one multiplet: 32 lines
LINE_SNR = 5.             # a maximum of a window is called a line from this height over the window's level


def fit_multiplet(store, data, spectrum, low_ppm, high_ppm, multiplets, fewest_couplings, most_couplings, seconds=None) -> str:
    import time

    from . import multiplet_fit

    found = _spectrum(data, spectrum)
    x, y, noise, mhz = _trace(store, found)
    if not mhz:
        raise ValueError(f"{spectrum} has no spectrometer frequency: couplings in Hz cannot be fitted.")
    low, high, first, last = _stretch(x, low_ppm, high_ppm, spectrum)
    if last - first < 24 or (high - low) * mhz > FIT_HZ:
        raise ValueError(f"Give a stretch of at least 24 points and at most {FIT_HZ:g} Hz ({FIT_HZ / mhz:.2f} ppm here) that holds the multiplet "
                         "and a little baseline either side.")
    count = int(multiplets)
    fewest, most = sorted((max(int(fewest_couplings), 0 if count == 1 else 1), min(int(most_couplings), MOST_COUPLINGS)))
    if count not in (1, 2):
        raise ValueError("multiplets is 1 or 2: one multiplet, or two that overlap.")
    models = ([(n,) for n in range(fewest, most + 1)] if count == 1 else
              [(a, b) for a in range(fewest, most + 1) for b in range(fewest, most + 1) if abs(a - b) <= 1])
    started = time.monotonic()
    lines = [f"{spectrum} {found['kind']}, {high:.4f} to {low:.4f} ppm ({last - first} points): first-order multiplets fitted, every line "
             "with one width, on a straight baseline. rms: what the fit leaves, in units of the spectrum's noise (1 would be a perfect fit; "
             "second-order shapes and neighbours keep it higher). Read the number of couplings (the vicinal neighbours) from where the rms "
             "stops falling: a model with one coupling more always fits a little better. Solutions: distinct fits within 10% of that rms "
             "(more than one: these couplings are not pinned down). Areas in units of the noise times Hz, as fit_lines and integrate give theirs."]
    rows, solved = [], []
    for counts in models:   # fewest couplings first: each model starts from the smaller ones' fits
        left = (seconds or FIT_SECONDS) - (time.monotonic() - started)   # ``seconds``: the sheet's shorter ceiling
        fitted = multiplet_fit.fit(x[first:last] * mhz, y[first:last], noise, counts, max(left, 0.), smaller=solved)
        solved.append((counts, fitted["values"]))
        rows.append((fitted["rms"], counts))
        said = []
        for name, item in zip("AB", fitted["multiplets"]):
            js = ", ".join(f"{j:.1f}" for j in item["couplings_hz"])
            said.append((f"{name} " if count == 2 else "") + f"{item['centre_hz'] / mhz:.4f} ppm, "
                        + (f"J {js} Hz (sum {sum(item['couplings_hz']):.1f}), " if js else "a singlet, ") + f"area {item['area'] / noise:.0f}")
        lines.append(f"{' + '.join(str(n) for n in counts)} couplings: rms {fitted['rms']:.1f} | " + " | ".join(said)
                     + f" | width {fitted['width_hz']:.2f} Hz | {fitted['solutions']} solution{'s' if fitted['solutions'] != 1 else ''} of {fitted['starts']} starts"
                     + (" (time ran out before the search settled: a rerun may differ)" if fitted["cut"] else ""))
    best = min(rows)
    lines.append(f"Least rms: {' + '.join(str(n) for n in best[1])} couplings ({best[0]:.1f}). Fitted in {time.monotonic() - started:.0f} s.")
    return "\n".join(lines)


def _counted(store, found):
    """(the tube's amounts in this 1H spectrum, shift, flattened values over the medium's base, noise) as the app's own
    hydrogen counts read them (``consult._hydrogens``); raises where the app measured no amounts here."""
    import numpy as np

    from . import amounts, tubes
    from .processed_spectra import effective_experiment
    from .spectral_screen import noise_sd

    if found["isotopes"] != ["1H"]:
        raise ValueError(f"{found['label']} is no 1H spectrum: hydrogens are counted in 1H spectra.")
    experiment = effective_experiment(store, store.get("experiment", found["experiment_id"]))
    record = tubes.current(store)
    ids = {experiment["id"], experiment.get("source_experiment_id")}
    tube = next((tube for tube in (record or {}).get("tubes", []) if tube.get("measured") and tube.get("experiment_id") in ids), None)
    if tube is None or not tube["measured"].get("unit_area"):
        raise ValueError(f"The app measured no amounts in {found['label']} (no compound found to count against): use integrate or amount, "
                         "which take a window of your choice as the unit.")
    axis, values = store.read_array(experiment["axes"][0]["values_hash"]), np.real(np.asarray(store.read_array(experiment["data_hash"])))
    x, flat, _ = amounts.baseline(axis, values - tubes._pedestal_of(store, experiment, axis, values))
    order = np.argsort(x)
    return tube, np.asarray(x, dtype=float)[order], np.asarray(flat, dtype=float)[order], float(noise_sd(values)) or 1.


ASSIGN_REACH = {"13C": 6., "1H": .6}   # how far from a predicted shift a measured peak is offered as a candidate
ASSIGN_MOST = 3                          # candidates listed per position
# Quick analysis's pass 2 lays up to ten proposals at once: in full they were 56 % of its question (238k of 427k
# characters over 12 live runs) and 18 of 117 ran past the tool's length cap, their last positions never shown
ASSIGN_BRIEF_MOST = 2


def _labels(names) -> str:
    """Carbon labels in number order: "C3, C6, C11"."""
    return ", ".join(sorted(names, key=lambda name: (len(name), name)))


def _brief_hsqc(h: float, c: float, tag: str, fits: set, expected: int, partners: set, cosy_expected: bool) -> str:
    """One HSQC candidate of a position in ``assign``'s brief form. ``tag``: the signal table's id (" [M126]" or "");
    ``fits``: labels of the carbons whose HMBC from this hydrogen was seen, of ``expected`` two or three bonds away;
    ``partners``: labels of the neighbouring carbons whose hydrogens show a COSY to it; ``cosy_expected``: the position
    has such neighbours, so a missing COSY is said (it counts against the candidate)."""
    return (f"HSQC {h:.3f} / {c:.1f}{tag}: HMBC {_labels(fits) or 'none'} ({len(fits)}/{expected})"
            + (f"; COSY {_labels(partners)}" if partners else "; no COSY" if cosy_expected else ""))


def assign(store, data, smiles, brief: bool = False) -> str:
    """A structure laid against the analyzed timepoint's peaks, position by position: for each carbon (equivalent ones
    together) its predicted 13C and 1H shifts and the measured candidates: HSQC cross-peaks near both, 13C lines near
    the prediction, and for each candidate the HMBC and COSY peaks that fit the structure's bonds (an HMBC to a carbon
    two or three bonds away, a COSY to a hydrogen on the next carbon). The independent analysts wrote
    1.5 times the app's carbon assignments from peaks that all lay in the workspace; this makes a full assignment one
    call. The prediction orders the candidates and decides nothing. ``brief``: ``ASSIGN_BRIEF_MOST`` candidates per
    position, each naming the carbons its HMBC and COSY reach without their shifts (Quick analysis's pass 2)."""
    from rdkit import Chem

    from . import consult, diastereomers, equivalence, first_order, shift_error, signal_table
    from .processing import normalize_solvent

    if isinstance(smiles, str) and any(sep in smiles for sep in (";", "\n")):
        parts = [s.strip() for s in re.split(r"[;\n]+", smiles) if s.strip()]
        if len(parts) > 1:
            smiles = parts
    if isinstance(smiles, (list, tuple)):
        batch = [str(s) for s in smiles if s]
        spectra = _analyzed_spectra(store, data)
        predict = consult._predictor()
        if batch and spectra and predict is not None:
            solvent = normalize_solvent(spectra[0]["solvent"] or "chloroform")
            canon = [Chem.MolToSmiles(m) for s in batch if (m := Chem.MolFromSmiles(s)) is not None]
            if canon:
                try:
                    predict(list(dict.fromkeys(canon)), solvent)
                except Exception:
                    pass
        return "\n\n".join(f"=== {s} ===\n{assign(store, data, s, brief=brief)}" for s in batch)

    mol = Chem.MolFromSmiles(str(smiles))
    predict = consult._predictor()
    if mol is None:
        return f"{smiles} is not a structure the app can read."
    if predict is None:
        return "No shift prediction is available on this computer."
    spectra = _analyzed_spectra(store, data)
    if not spectra:
        return "The analyzed timepoint has no spectrum to assign against."
    solvent = normalize_solvent(spectra[0]["solvent"] or "chloroform")
    named = Chem.MolToSmiles(mol)   # as given: the predictor's 3D molecule may mark stereo the SMILES left open
    if not diastereomers.buildable(named):
        return (f"No 3D structure can have the stereocentres marked in {smiles} "
                "(check bridgehead/cage @/@@ tags with RDKit EmbedMolecule, or leave rigid cage bridgeheads unmarked).")
    entry = next(iter(((predict([named], solvent) or {}).get("predicted") or {}).values()), None)
    if entry is None:
        return f"The predictor could not predict {smiles}: give one stereoisomer, or assign it from the tables."
    # The atoms are numbered as the predictor's own molecule numbers them, never as a SMILES given here: one request
    # holding two spellings of a structure (pass 1's and its canonical form, predicted ahead) answers both in the first
    # one's atom order: numbered by the SMILES, a proposal's shifts fall on the wrong atoms or its assignment fails.
    whole = Chem.MolFromMolBlock(entry["molecule"]["molblock"], removeHs=False)
    if whole is None:
        return f"The predictor's answer for {smiles} could not be read: assign it from the tables."
    at = {name: index for index, name in enumerate(entry["molecule"]["atom_ids"])}
    heavy = {index: place for place, index in enumerate(atom.GetIdx() for atom in whole.GetAtoms() if atom.GetAtomicNum() != 1)}

    def position(name):
        """The heavy atom (in ``mol``) a shift's atom id names, or that its hydrogen sits on."""
        atom = whole.GetAtomWithIdx(at[name])
        return heavy[atom.GetNeighbors()[0].GetIdx() if atom.GetAtomicNum() == 1 else atom.GetIdx()]

    mol = Chem.RemoveAllHs(whole)   # heavy atoms keep their order
    carbon, hydrogen_all = {}, {}
    for row in entry["source"]["bundle"]["resonances"].get("13C", []):
        for name in row["atom_ids"]:
            carbon[position(name)] = row["shift_ppm"]
    for row in entry["source"]["bundle"]["resonances"].get("1H", []):
        for name in row["atom_ids"]:
            hydrogen_all.setdefault(position(name), []).append(row["shift_ppm"])
    hydrogen = {index: sum(values) / len(values) for index, values in hydrogen_all.items()}

    def peaks(kind):
        return [(peak["ppm"], peak.get("ppm2")) for item in spectra if item["kind"] == kind for peak in item["peaks"]]

    lines_13c, hsqc, hmbc, cosy = [ppm for ppm, _ in peaks("13C")], peaks("HSQC"), peaks("HMBC"), peaks("COSY")
    cosy += [(second, first) for first, second in cosy]
    sample = (store.list("analysis") or [{}])[-1].get("sample_id")
    table = (signal_table.table(store, sample) if sample else None) or {}
    items = [item for spectrum in table.get("spectra") or [] for item in spectrum.get("items") or []]
    typed = [(item["ppm"], item["id"]) for item in items]

    def signal(ppm):
        near = min(typed, key=lambda item: abs(item[0] - ppm), default=None)
        return f" [{near[1]}]" if near and abs(near[0] - ppm) <= .02 else ""

    def one_d(shift):
        """The 1H signals no known owns nearest a predicted shift, for a position no map shows (a formyl CH beside
        an amide's N-methyl was dropped for "no HSQC cross-peak" while its 8.41 singlet stood in the 1H): "8.41 s,
        0.05 H [M33]"."""
        near = sorted((item for item in items if not item.get("owner") and abs(item["ppm"] - shift) <= ASSIGN_REACH["1H"]),
                      key=lambda item: abs(item["ppm"] - shift))[:ASSIGN_MOST]
        return ", ".join(f"{item['ppm']:.2f} {item.get('multiplicity') or ''}".rstrip()
                         + (f", {item['hydrogens']:.2g} H" if isinstance(item.get("hydrogens"), (int, float)) else "")
                         + f" [{item['id']}]" for item in near)

    ranks = list(equivalence.ranks(mol))
    classes = {}
    for atom in mol.GetAtoms():
        # a carbon with a predicted 1H shift but none for itself stays (live, a formyl CH came back so, and the
        # position with its 8.4 ppm singlet dropped out of the assignment)
        if atom.GetAtomicNum() == 6 and (atom.GetIdx() in carbon or atom.GetIdx() in hydrogen):
            classes.setdefault(ranks[atom.GetIdx()], []).append(atom.GetIdx())
    paths = Chem.GetDistanceMatrix(mol)
    label = {index: f"C{place}" for place, members in enumerate(sorted(classes.values(), key=lambda members: -carbon.get(members[0], 0.)), 1) for index in members}

    def nearest(values, wanted: dict, reach, form) -> dict:
        """Each measured value once, under the position whose prediction lies nearest within reach: {"C1": ["165.6",
        ...], ...} in the order the positions first come."""
        made = {}
        for value in values:
            name = min(wanted, key=lambda key: abs(wanted[key] - value), default=None)
            if name is not None and abs(wanted[name] - value) <= reach:
                made.setdefault(form.format(value), name)
        grouped = {}
        for value, name in made.items():
            grouped.setdefault(name, []).append(value)
        return grouped

    def listing(grouped: dict) -> str:
        """"C2 135.4 131.9, C4 127.1": each position once with its values (a label per value was a third of the answer)."""
        return ", ".join(f"{name} {' '.join(values)}" for name, values in grouped.items())

    def near_carbons(members):
        """{label: predicted 13C} of the carbons two or three bonds from a member's hydrogens: one or two from the member."""
        return {label[other]: carbon[other] for other in label if other in carbon for index in members if int(paths[index][other]) in (1, 2)}

    has_2d_or_13c = any(item["kind"] in ("13C", "HSQC", "HMQC", "HMBC") for item in spectra)
    whole_shifts = ({at[aid]: row["shift_ppm"] for nuc in ("1H", "13C")
                     for row in entry["source"]["bundle"]["resonances"].get(nuc, [])
                     for aid in row["atom_ids"] if aid in at} if not has_2d_or_13c else {})
    heavy_to_whole = {place: idx for idx, place in heavy.items()}
    mhz = float(spectra[0].get("frequency_mhz") or 400.0)
    said = [f"{named} against {spectra[0]['timepoint']}: " + ", ".join(
        f"{item['label']} {item['kind']} ({len(item['peaks'])} peaks)" for item in spectra if item["kind"] in ("1H", "13C", "HSQC", "HMBC", "COSY")),
            "Predicted shifts order the candidates (within 0.6 ppm 1H, 6 ppm 13C) and decide nothing: a position is assigned by the "
            "HSQC, HMBC and COSY peaks that fit its bonds."]
    most = ASSIGN_BRIEF_MOST if brief else ASSIGN_MOST
    c_max_best = None
    has_unit_h = any(isinstance(it.get("hydrogens"), (int, float)) for it in items)
    for members in sorted(classes.values(), key=lambda members: -carbon.get(members[0], 0.)):
        atom = mol.GetAtomWithIdx(members[0])
        count, at_c = atom.GetTotalNumHs(), carbon.get(members[0])
        kind = {0: "C", 1: "CH", 2: "CH2", 3: "CH3"}[count] + (f" x{len(members)}" if len(members) > 1 else "")
        bonded = ", ".join(sorted({label.get(n.GetIdx(), n.GetSymbol()) for n in atom.GetNeighbors()}))
        head = f"{label[members[0]]} {kind} (bonded to {bonded}): predicted 13C " + (f"{at_c:.1f}" if at_c is not None else "none")
        if count:
            shift = hydrogen.get(members[0])
            head += f", 1H {shift:.2f}" if shift is not None else ""
            h_vals = hydrogen_all.get(members[0]) or []
            diast_line = ""
            if not brief and count == 2 and len(h_vals) >= 2 and (max(h_vals) - min(h_vals)) >= 0.03:
                diast_line = f"    diastereotopic 1H predicted: {min(h_vals):.2f}, {max(h_vals):.2f} ppm (split {max(h_vals) - min(h_vals):.2f} ppm)"
            if not has_2d_or_13c:
                p90 = shift_error.within(atom)
                reach_1h = max(0.35, 1.5 * p90)
                pat = first_order.kind(whole, [heavy_to_whole[m] for m in members if m in heavy_to_whole], whole_shifts, mhz)
                exp_mult = pat["multiplicity"] if pat else ""
                near_items = sorted(
                    (it for it in items if not it.get("owner") and shift is not None and abs(it["ppm"] - shift) <= reach_1h),
                    key=lambda it: abs(it["ppm"] - shift),
                )[:most]
                if has_unit_h and shift is not None:
                    tot_h = sum(float(it["hydrogens"]) for it in items
                                if isinstance(it.get("hydrogens"), (int, float)) and abs(it["ppm"] - shift) <= max(0.40, 2.0 * p90))
                    bound = tot_h / max(count * len(members), 1)
                    if c_max_best is None or bound < c_max_best[0]:
                        c_max_best = (bound, label[members[0]])
                if near_items:
                    near_str = ", ".join(
                        f"{it['ppm']:.2f} {it.get('multiplicity') or ''}".rstrip()
                        + (f", {it['hydrogens']:.2g} H" if isinstance(it.get("hydrogens"), (int, float)) else "")
                        + f" [{it['id']}]"
                        for it in near_items
                    )
                    said.append(head + f"; 1H signals near: {near_str}")
                    if diast_line:
                        said.append(diast_line)
                    if not brief:
                        said.append(f"    1D guide: p90 ±{p90:.2f} ppm{', expected ' + exp_mult if exp_mult else ''}")
                else:
                    said.append(head + f": no 1H signal within {reach_1h:.2f} ppm")
                    if diast_line:
                        said.append(diast_line)
                continue
            found = sorted(((abs(h - (shift if shift is not None else h)) / ASSIGN_REACH["1H"] + abs(c - at_c) / ASSIGN_REACH["13C"], h, c)
                            for h, c in hsqc if at_c is not None and abs(c - at_c) <= ASSIGN_REACH["13C"]
                            and (shift is None or abs(h - shift) <= ASSIGN_REACH["1H"])))[:most]
            lines_1h = one_d(shift) if not found and shift is not None else ""
            said.append(head + ("" if found else ": no HSQC cross-peak near both" + (f"; 1H signals near: {lines_1h}" if lines_1h else "")))
            if diast_line:
                said.append(diast_line)
            expected = near_carbons(members)
            beside = {label[n.GetIdx()]: hydrogen[n.GetIdx()] for index in members for n in mol.GetAtomWithIdx(index).GetNeighbors()
                      if n.GetIdx() in hydrogen and n.GetIdx() in label and n.GetIdx() not in members}
            for _, h, c in found:
                seen = [value for column, value in hmbc if abs(column - h) <= .03]
                fits = nearest(seen, expected, ASSIGN_REACH["13C"], "{:.1f}")
                partners = nearest([value for column, value in cosy if abs(column - h) <= .03], beside, ASSIGN_REACH["1H"], "{:.2f}")
                if brief:
                    said.append("    " + _brief_hsqc(h, c, signal(h), set(fits), len(expected), set(partners), bool(beside)))
                    continue
                said.append(f"    HSQC {h:.3f} / {c:.1f}{signal(h)}: HMBC {len(fits)}/{len(expected)}" + (f": {listing(fits)}" if fits else "")
                            + (f"; COSY {listing(partners)}" if partners else "; no COSY" if beside else ""))
        else:
            if not has_2d_or_13c:
                said.append(head)
                continue
            found = sorted((abs(value - at_c), value) for value in lines_13c + [c for _, c in hmbc] if abs(value - at_c) <= ASSIGN_REACH["13C"])
            kept = []
            for _, value in found:   # a 13C line and the HMBC carbons at it are one candidate
                if not any(abs(value - other) <= .4 for other in kept):
                    kept.append(value)
            said.append(head + ("" if kept else ": no 13C line or HMBC carbon near it"))
            sources = {label[other]: hydrogen[other] for other in label if other in hydrogen for index in members if int(paths[index][other]) in (1, 2)
                       and mol.GetAtomWithIdx(other).GetTotalNumHs()}
            for value in kept[:most]:
                columns = [column for column, c in hmbc if abs(c - value) <= .6]
                fits = nearest(columns, sources, ASSIGN_REACH["1H"], "{:.2f}")
                line = any(abs(value - line) <= .25 for line in lines_13c)
                if brief:
                    said.append(f"    {value:.1f} ({'13C' if line else 'HMBC only'}): HMBC from "
                                + (_labels(fits) or "none") + f" ({len(fits)}/{len(sources)})")
                    continue
                said.append(f"    {value:.1f} ({'13C line' if line else 'HMBC only'}): HMBC from {len(fits)}/{len(sources)}"
                            + (f": {listing(fits)}" if fits else ""))
    if not has_2d_or_13c and c_max_best is not None:
        said[1] += f" 1D stoichiometric upper bound: at most {c_max_best[0]:.3g} mol/unit (limited by {c_max_best[1]})."
    return "\n".join(said)


def predicted_in(tube, labels: dict, low: float, high: float) -> tuple[float, list[str], list[str], dict]:
    """(hydrogens, their sources in words, signals partly inside in words, hydrogens by compound) the listed compounds
    predict between ``low`` and ``high`` ppm at the amounts the app measured in this tube: each signal's hydrogens
    times its compound's amount, counted where the signal stands (observed, else predicted)."""
    import numpy as np

    inside, partly, expected, by = [], [], 0., {}
    for row in tube["measured"].get("rows") or []:
        label = labels.get(row["id"], "a compound no longer listed")
        for signal in row.get("signals") or []:
            at = signal.get("observed_ppm")
            at = at if at is not None else float(np.mean(signal.get("predicted_ppm") or [np.nan]))
            span = sorted(signal.get("range_ppm") or [at, at])
            if not row.get("amount") or not signal.get("hydrogens") or np.isnan(at):
                continue
            if low <= at <= high:
                expected += signal["hydrogens"] * row["amount"]
                by[label] = by.get(label, 0.) + signal["hydrogens"] * row["amount"]
                inside.append(f"{label} {signal['hydrogens']:g} H × {row['amount']:.3g} = {signal['hydrogens'] * row['amount']:.3g} (its signal at {at:.3f})")
            elif span[0] < high and span[1] > low:
                partly.append(f"{label}'s signal at {at:.3f} ({span[1]:.3f} to {span[0]:.3f} ppm)")
    return expected, inside, partly, by


def hydrogens_in_window(store, data, spectrum, low_ppm, high_ppm) -> str:
    import numpy as np

    from . import amounts

    found = _spectrum(data, spectrum)
    tube, x, flat, noise = _counted(store, found)
    low, high, first, last = _stretch(x, low_ppm, high_ppm, spectrum)
    unit = tube["measured"]["unit_area"]
    labels = {item["id"]: item["label"] for item in data["listed"]}
    measured, over_flat = amounts.local_integral(x, flat, low, high) / unit, amounts.integral(x, flat, low, high) / unit
    sd = noise * abs(float(np.median(np.diff(x)))) * (last - first) ** .5 / unit
    expected, inside, partly, _ = predicted_in(tube, labels, low, high)
    reference = labels.get(tube["reference"]["id"], "the reference compound")
    lines = [f"{spectrum} {found['kind']}, {high:.4f} to {low:.4f} ppm, in hydrogens with one H of {reference} = 1 (the app's amounts): "
             f"{measured:.3g} ± {sd:.2g} H measured over a straight line through the stretches beside the window "
             f"({over_flat:.3g} over the spectrum's flat baseline; ± is what the noise alone gives).",
             "Predicted here by the listed compounds the app measured an amount for: "
             + (f"{expected:.3g} H: " + "; ".join(inside) if inside else "none") + ".",
             f"Measured less predicted: {measured - expected:+.3g} H"
             # the baseline is the larger doubt, not the noise: accounted for when the prediction lies between the two readings
             + (" (the prediction lies between the two baselines' readings: the window is accounted for)."
                if min(measured, over_flat) - 3 * sd <= expected <= max(measured, over_flat) + 3 * sd else
                " (more is here than those compounds give)." if measured > expected else " (less is here than those compounds should give).")]
    if partly:
        lines.append("Partly inside the window, not counted: " + "; ".join(partly) + ".")
    lines.append("A listed compound without a measured amount is not counted; an amount is the app's own and to be checked (amounts).")
    return "\n".join(lines)


def upper_bound(store, data, spectrum, low_ppm, high_ppm) -> str:
    import numpy as np

    found = _spectrum(data, spectrum)
    tube, x, flat, noise = _counted(store, found)
    low, high, first, last = _stretch(x, low_ppm, high_ppm, spectrum)
    mhz = found.get("frequency_mhz")
    from scipy.signal import find_peaks

    # the tallest maximum inside the window, over the window's own level: a rise toward an end is a neighbour's flank and no line
    # here, and the tallest of some thousand points of noise alone stands near four times the noise
    tops, _ = find_peaks(flat[first:last], prominence=3 * noise)   # it stands out on both sides: a ripple on a flank does not
    level = float(np.median(flat[first:last]))
    top = first + int(tops[np.argmax(flat[first:last][tops])]) if len(tops) else first + int(np.argmax(flat[first:last]))
    snr = float((flat[top] - level) / noise) if len(tops) else 0.
    shape = tube.get("line_shape") or {}
    width = float(shape.get("width_hz") or 1.)
    if not mhz:
        raise ValueError(f"{spectrum} has no spectrometer frequency: a line's area cannot be told from its height.")
    # a Lorentzian line's area is pi / 2 times its full width at half height times its height
    one = tube["measured"]["unit_area"] / (np.pi / 2 * width / mhz) / noise   # the height, over the noise, of a singlet of one hydrogen at amount 1
    labels = {item["id"]: item["label"] for item in data["listed"]}
    reference = labels.get(tube["reference"]["id"], "the reference compound")
    return "\n".join([
        f"{spectrum} {found['kind']}, {high:.4f} to {low:.4f} ppm: "
        + (f"the tallest line stands at {x[top]:.4f} ppm, {snr:.1f} times the noise above the window's level." if snr >= LINE_SNR else
           f"no line stands {LINE_SNR:g} times the noise above the window's level (its tallest point inside, at {x[top]:.4f} ppm, stands "
           f"{snr:.1f} times: noise alone reaches that; a rise toward an end of the window is a neighbour's flank)."),
        f"A singlet of one hydrogen of a compound at amount 1 (one H of {reference} = 1) would stand {one:.0f} times the noise at this "
        f"spectrum's line width ({width:.1f} Hz at half height" + (f", the {shape['on']} line's" if shape.get("on") else ", assumed") + ").",
        f"Upper bound for a compound that would show a singlet of n hydrogens in this window: {max(snr, 3.) / one:.2g} / n of the unit"
        + (" (from the tallest line, were it that singlet)" if snr >= LINE_SNR else " (from its tallest point, or three times the noise)")
        + f". A signal split into k lines of equal height: k times that. What the noise alone hides: {3 / one:.2g} per hydrogen.",
        "A broader line (exchange, unresolved coupling) hides more in proportion to its width; a line on a larger one's flank is not seen "
        "by this at all: read_trace shows the stretch."])


BOUNDS_RECORD = ("On five terpene mixtures with known ratios: with predicted shifts the fit called 2 of 20 present "
                 "compounds present and its near-best range held the true share 16 of 20 times; the peaks' range held it 20 of 20 "
                 "but forced nothing; with measured shifts the fit called 16 of 20 and its range held the share only 2 to 5 times. "
                 "So: the fit's amount is the best single number, its near-best range is too narrow, and the peaks' range is the "
                 "honest error bar; neither decides presence from predicted 1H shifts alone.")


def amount_bounds(store, data, spectrum, unit=None) -> str:
    from . import joint_fit, regions
    from .screening_workflow import capture_screen_inputs, fit_inputs

    found = _spectrum(data, spectrum)
    if found.get("isotopes") != ["1H"]:
        raise ValueError("Give a 1H spectrum.")
    listed = {item["id"]: item for item in data["listed"]}
    unit_id = None
    if unit:
        unit_id = next((item["id"] for item in data["listed"] if item["label"] == str(unit).strip().upper()), None)
        if unit_id is None:
            raise ValueError(f"No listed compound {unit}; give a label such as C1.")
    experiment = next((item for item in store.list("experiment") if item["id"] == found["experiment_id"]), None)
    given = fit_inputs(store, capture_screen_inputs(store), experiment) if experiment else None
    if given is None:
        return "No listed compound has predicted 1H shifts for this spectrum yet; run the app's analysis first."
    components = [item for item in given["components"] if item["id"] in listed]
    fit = joint_fit.fit_mixture(components, given["spectrum"], families=given["families"])
    peaks = joint_fit.find_peaks(given["spectrum"])
    hidden = 2 * given["spectrum"]["line_area_at_threshold"]
    shares = regions.bounds(components, peaks, hidden=hidden)
    ratios = regions.bounds(components, peaks, hidden=hidden, unit=unit_id) if unit_id else None
    lines = [f"{found['label']} 1H, {len(components)} listed compounds with predicted shifts, as shares of their moles (they sum to 1). "
             "The fit: the best single explanation of the peaks, and the range of near-best ones. The peaks allow: every amount "
             "for which each predicted group finds its area within 3 standard deviations of its shift, compounds sharing peaks, "
             f"the peaks explained as fully as the listed compounds can ({100 * (shares['unexplained'] or 0):.0f} % of the area "
             "cannot be). " + BOUNDS_RECORD]
    if unit_id:
        lines.append(f"Per mol of {listed[unit_id]['label']}: the range the peaks allow, after the share (no upper limit where "
                     f"{listed[unit_id]['label']} itself could be absent).")
    for item in sorted(components, key=lambda item: -fit["fractions"].get(item["id"], 0.)):
        key, label = item["id"], listed[item["id"]]["label"]
        line = (f"{label} {listed[key].get('name') or listed[key]['smiles']}: fit {fit['fractions'][key]:.2f} (near-best "
                f"{fit['low'][key]:.2f} to {fit['high'][key]:.2f}); the peaks allow {shares['low'][key]:.2f} to {shares['high'][key]:.2f}")
        if key in shares["forced"]:
            line += ", above zero because a peak only it reaches must be explained"
        if ratios and key != unit_id:
            high = ratios["high"][key]
            line += f"; per mol of {listed[unit_id]['label']} {ratios['low'][key]:.2f} to " + ("no limit" if high == float("inf") else f"{high:.2f}")
        trades = [listed[other]["label"] for other in fit["trades_with"].get(key, []) if other in listed]
        lines.append(line + (f"; trades share with {', '.join(trades)}" if trades else ""))
    return "\n".join(lines)


def check_candidate(store, data, compound) -> str:
    import re

    from . import consult, sheet

    text = str(compound).strip()
    listed = next((item for item in data["listed"] if item["label"] == text.upper()), None)
    smiles = listed["smiles"] if listed else text
    if not consult._masses(smiles) and not listed:
        raise ValueError("Give a listed compound's label (C3) or one complete SMILES.")
    sample = (store.list("analysis") or [{}])[-1].get("sample_id")
    lines = [f"{listed['label'] + ' ' if listed else ''}{smiles}: everything the data say of it, in one table"]
    if listed:
        rows = {row["id"]: row for tube in (consult._produced("tubes", "current", store) or {}).get("tubes", []) if tube.get("measured")
                for row in tube["measured"].get("rows", [])}
        row = rows.get(listed["id"])
        from .tubes import amount_text
        lines.append(f"The app's word: {listed['word'] or 'not compared'}" + (f"; amount {amount_text(row)}" if row and row.get("amount") else "; no amount measured"))
        block = (consult._produced("evidence_table", "table", store, sample) or {}).get(listed["id"]) or {}
        lines += consult._produced("evidence_table", "lines", block) or [] if block else []   # its evidence, in its owner's lines
    predicted = predict_shifts(store, data, smiles)
    lines.append("Predicted: " + " | ".join(predicted.splitlines()[:6]))
    # each predicted 1H shift against the nearest measured signal of the typed table, with who has it now
    table = consult._produced("signal_table", "table", store, sample) or {}
    items = [item for spectrum in table.get("spectra") or [] for item in spectrum.get("items") or []]
    proton = next((line for line in predicted.splitlines() if line.startswith("1H")), "")
    shifts = sorted({float(value) for value in re.findall(r"(?<![\d.])(\d{1,2}\.\d{2,3})(?!\d)", proton.split(":", 1)[-1])}, reverse=True)
    if items and shifts:
        claims = consult._produced("claims", "claimed", store, sample) or {}
        names = sheet.labels(store)
        near = []
        for shift in shifts[:24]:
            item = min(items, key=lambda item: abs(item["ppm"] - shift))
            if abs(item["ppm"] - shift) > NEAR_CHECK_PPM:
                near.append(f"{shift:.2f}: nothing within {NEAR_CHECK_PPM:g}")
                continue
            owner = item.get("owner")
            who = (f"{owner['kind']} {owner['name']}" if owner else "claimed by " + ", ".join(names.get(key, "?") for key in claims[item["id"]])
                   if claims.get(item["id"]) else "unclaimed")
            size = f"{item['hydrogens']:.2g} H" if item.get("hydrogens") is not None else f"{max(100 * (item.get('relative') or 0.), .01):.2g} %"
            near.append(f"{shift:.2f}: {item['id']} {item['ppm']:.3f} {item.get('multiplicity') or '?'} {size}, {who}")
        lines.append("Each predicted 1H shift and the nearest measured signal: " + "; ".join(near))
    maps = _pairs_in_map(store, data, smiles, listed["label"] if listed else "")   # its predicted C-H pairs, where they are expected
    if maps:
        lines.append(maps)
    masses = consult._masses(smiles)
    for run in consult._components(store, data) if data["lcms"] and masses else []:
        hits = [part for part in run["components"] if part.get("neutral_mass") is not None and any(abs(mass - part["neutral_mass"]) <= run["tolerance_da"] for mass in masses)]
        lines.append(f"LC-MS {run['timepoint']}, M {masses[0]:.1f}: " + ("; ".join(
            consult._component_line(part, data.get("elements") or ["C", "H", "N", "O"], run["tolerance_da"]) for part in hits[:3])
            if hits else "no component has its mass"))
    return "\n".join(lines)


NEAR_CHECK_PPM = .15      # a predicted 1H shift is set beside the nearest measured signal within this (the predictor's usual error)


def lookup_signals(store, data, signals, snr=None) -> str:
    from . import consult
    from .processing import normalize_solvent

    if not signals:
        raise ValueError("Give the signals of one compound: each with its shift and multiplicity, and its hydrogens where known.")
    # "mult" for "multiplicity", as pass 1 of Quick analysis wrote it in every one of four runs
    signals = [dict(item, multiplicity=item.get("multiplicity") or item.get("mult") or item.get("pattern")) for item in signals]
    if any(not item["multiplicity"] for item in signals):
        raise ValueError("Each signal needs its multiplicity (s, d, t, q, dd, m, br ...) beside its ppm.")
    proton = next((spectrum for spectrum in data["spectra"] if spectrum["isotopes"] == ["1H"]), None)
    solvent = normalize_solvent((proton or {}).get("solvent") or "")
    hydrogens = [int(round(item["hydrogens"])) if item.get("hydrogens") else None for item in signals]
    hits = consult._produced("signal_table", "lookup", [float(item["ppm"]) for item in signals], [str(item["multiplicity"]) for item in signals],
                             hydrogens, solvent, float(snr) if snr is not None and len(signals) == 1 else None)
    if hits is None:
        raise ValueError("The first analysis's lookup of signals is not part of this build: name the compound from the data and predict_shifts.")
    asked = ", ".join(f"{float(item['ppm']):.3f} ({item['multiplicity']}" + (f", {count} H" if count else "") + ")" for item, count in zip(signals, hydrogens))
    lines = [f"Lookup of {asked} as one compound in {solvent or 'an unnamed solvent'}: {len(hits)} hit{'s' if len(hits) != 1 else ''}, the best first. "
             "A hit is a proposal to compare with the data, never a result. A hit from the residue table rests on measured lines of that "
             "compound in this NMR solvent with their multiplicities (every line within 0.05 ppm); one from the shift index rests on "
             "predicted shifts of its C-H hydrogens alone (within 0.15 ppm, hydrogens in the set's ratio), without multiplicities and "
             "without the solvent, so several compounds can fit as well: it is the weaker of the two."]
    for hit in hits:
        agrees = hit.get("agrees") or {}
        said = [f"shifts {agrees.get('shifts')}"] + [f"{name} {'agrees' if agrees[name] else 'does not agree'}" if agrees.get(name) is not None else f"{name} not checked"
                                                     for name in ("pattern", "ratio")]
        lines.append(f"{hit['name']} ({hit.get('smiles') or 'no structure'}): {hit['source']}, score {hit['score']:.3g} (lower is closer); " + ", ".join(said))
    if not hits:
        lines.append("Nothing fits: fewer than three signals with known hydrogens are not searched in the shift index, and a lone line "
                     "is looked up only when it stands 200 times the noise or taller (give snr).")
    return "\n".join(lines)


def list_peaks(store, data, spectrum, low_ppm, high_ppm) -> str:
    from . import consult
    from .processed_spectra import effective_experiment

    found = _spectrum(data, spectrum)
    low, high = sorted((float(low_ppm), float(high_ppm)))
    peaks = [peak for peak in found["peaks"] if low <= peak["ppm"] <= high]
    lines = [f"{spectrum} {found['kind']}, {found['isotopes'][0]} {high:.3f} to {low:.3f} ppm, the app's picked peaks ({found['columns']}): "
             f"{len(peaks)}; {_reference(store, found)}"]
    lines += [peak["text"] + (" -> " + ", ".join(peak["assigned"]) if peak["assigned"] else "") for peak in peaks]
    if found["isotopes"] == ["1H"]:
        experiment = effective_experiment(store, store.get("experiment", found["experiment_id"]))
        multiplets = [item for item in consult._multiplets(store, experiment) if low <= item["ppm"] <= high]
        largest = max((item.get("fitted_area") or 0. for item in multiplets), default=0.) or 1.
        lines.append(f"Multiplets by the app's line fitting (area with the largest here = 100): {len(multiplets)}")
        lines += [f"{item['ppm']:.3f} ({item['category']}{consult._couplings(item.get('couplings_hz'))}; {item.get('line_count', '?')} lines over "
                  f"{item['range_ppm'][1]:.3f} to {item['range_ppm'][0]:.3f}; area {100 * (item.get('fitted_area') or 0.) / largest:.1f})"
                  for item in sorted(multiplets, key=lambda item: -item["ppm"])]
    return "\n".join(lines)


def read_map(store, data, spectrum, f2_low_ppm, f2_high_ppm, f1_low_ppm, f1_high_ppm) -> str:
    import numpy as np
    from scipy.ndimage import maximum_filter

    from . import consult

    found = _spectrum(data, spectrum)
    if len(found["isotopes"]) != 2:
        raise ValueError(f"{spectrum} is no map: read it with read_trace.")
    (x, y), values, noise = consult._arrays(store, found["experiment_id"])
    (low2, high2), (low1, high1) = sorted((float(f2_low_ppm), float(f2_high_ppm))), sorted((float(f1_low_ppm), float(f1_high_ppm)))
    columns, rows = np.flatnonzero((x >= low2) & (x <= high2)), np.flatnonzero((y >= low1) & (y <= high1))
    if not len(columns) or not len(rows):
        raise ValueError(f"{spectrum} has no points in that box; it runs {x.max():.2f} to {x.min():.2f} ppm ({found['isotopes'][0]}) "
                         f"by {y.max():.2f} to {y.min():.2f} ppm ({found['isotopes'][1]}).")
    box = values[np.ix_(rows, columns)]
    size = np.abs(box)
    tops = np.argwhere((size == maximum_filter(size, size=3)) & (size >= MAP_SNR * noise))
    tops = sorted(tops, key=lambda place: -size[place[0], place[1]])
    from .map_artifacts import above_surroundings, map_levels, stands_out
    whole = np.abs(values)
    column_level, row_level = map_levels(values)   # a maximum no taller than its row or column usually is: a ridge
    signed = bool((values <= -MAP_SNR * noise).any())
    lines = [f"{spectrum} {found['kind']}, {found['isotopes'][0]} {high2:.3f} to {low2:.3f} by {found['isotopes'][1]} {high1:.2f} to {low1:.2f} ppm "
             f"({len(columns)} by {len(rows)} points): {len(tops)} maxima at {MAP_SNR:g} times the map's noise or more"
             + (f", the {MOST_MAXIMA} strongest given" if len(tops) > MOST_MAXIMA else "") + f"; {_reference(store, found)}"
             + ("; + or - is the sign of the peak" if signed else "")]
    for row, column in tops[:MOST_MAXIMA]:
        value = box[row, column]
        lines.append(f"{x[columns[column]]:.3f} / {y[rows[row]]:.2f}: {abs(value) / noise:.0f} times the noise"
                     + ((" +" if value > 0 else " -") if signed else "")
                     + (f", {over / noise:.0f} above its surroundings"
                        if stands_out(abs(value), row_level[rows[row]], column_level[columns[column]], noise)
                        and (over := above_surroundings(whole, rows[row], columns[column])) >= MAP_SNR * noise else
                        " (no taller than its row, its column or its surroundings: a ridge or the foot of a taller peak)"))
    return "\n".join(lines)


_PEAKS, _PEAKS_LOCK = {}, threading.Lock()   # experiment id -> (the map's values, its ``map_peaks``)


def _map_peaks(store, found) -> tuple:
    """(x, y, noise, [(1H, 13C or 15N, height over noise, height above its surroundings over noise, sign)]) of a map: its
    maxima that stand out of their row and column (``map_artifacts.stands_out``) and ``MAP_SNR`` times the noise above
    their surroundings (``map_artifacts.above_surroundings``): neither a ridge nor the foot of a taller peak.

    Kept with the very array ``consult._arrays`` gives (which it keeps by the map's data as compared, so a new
    processing is a new array and the peaks are found again): one sheet looked the same HSQC up seven times, 5 s
    each on a crude."""
    from . import consult

    (x, y), values, noise = consult._arrays(store, found["experiment_id"])
    with _PEAKS_LOCK:
        kept = _PEAKS.get(found["experiment_id"])
    if kept is None or kept[0] is not values:
        kept = (values, tuple(map_peaks(x, y, values, noise)))
        with _PEAKS_LOCK:
            if len(_PEAKS) >= 6:   # the maps of one experiment are enough
                _PEAKS.clear()
            _PEAKS[found["experiment_id"]] = kept
    return x, y, noise, list(kept[1])


def map_peaks(x, y, values, noise) -> list[tuple]:
    """``_map_peaks``'s list on the arrays themselves (values indexed [y, x], the sign kept): the Analysis's code helper
    reads a map with it."""
    import numpy as np

    from .map_artifacts import STANDS_OUT, above_surroundings_many, local_tops, map_levels

    size = np.abs(values)
    column_level, row_level = map_levels(values)
    rows, columns = np.nonzero(local_tops(size) & (size >= MAP_SNR * noise))
    heights = size[rows, columns]
    # ``map_artifacts.stands_out`` of each maximum at once
    standing = heights >= STANDS_OUT * np.maximum(np.maximum(row_level[rows], column_level[columns]), noise)
    rows, columns, heights = rows[standing], columns[standing], heights[standing]
    over = above_surroundings_many(size, rows, columns)
    return [(float(x[column]), float(y[row]), float(height) / noise, float(above) / noise, "+" if values[row, column] > 0 else "-")
            for row, column, height, above in zip(rows, columns, heights, over) if above >= MAP_SNR * noise]


def _chance(x, y, peaks, within_h: float, within_c: float) -> float:
    """The share of random places of a map at which a box of this size holds one of its peaks: what a lookup finds
    where nothing is expected. 2,000 places, always the same ones."""
    import numpy as np

    if not peaks:
        return 0.
    spots = np.random.default_rng(7).uniform([max(float(np.min(x)), .5), max(float(np.min(y)), 10.)],
                                             [min(float(np.max(x)), 9.), min(float(np.max(y)), 150.)], size=(2000, 2))
    hs, cs = np.array([peak[0] for peak in peaks]), np.array([peak[1] for peak in peaks])
    return float(np.mean([bool(np.any((np.abs(hs - h) <= within_h) & (np.abs(cs - c) <= within_c))) for h, c in spots]))


def _hsqc(data: dict, spectrum=None) -> dict:
    found = _spectrum(data, spectrum) if spectrum else next((item for item in data["spectra"] if item.get("kind") == "HSQC"), None)
    if found is None or found.get("isotopes") != ["1H", "13C"]:
        raise ValueError("There is no HSQC in this experiment." if not spectrum else f"{spectrum} is no 1H-13C map.")
    return found


def cross_peak_at(store, data, h_ppm, c_ppm, spectrum=None, h_within=None, c_within=None) -> str:
    found = _hsqc(data, spectrum)
    within_h, within_c = float(h_within or CROSS_H), float(c_within or CROSS_C)
    x, y, noise, peaks = _map_peaks(store, found)
    near = sorted((peak for peak in peaks if abs(peak[0] - float(h_ppm)) <= within_h and abs(peak[1] - float(c_ppm)) <= within_c),
                  key=lambda peak: -peak[2])
    said = (f"{found['label']} {found['kind']} at {float(h_ppm):.2f} / {float(c_ppm):.1f} ppm (within {within_h:g} and {within_c:g} ppm): ")
    if near:
        said += "; ".join(f"cross-peak {h:.3f} / {c:.2f}, {out:.0f} times the noise above its surroundings ({snr:.0f} as read)"
                          + (f" ({sign})" if any(peak[4] == "-" for peak in peaks) else "") for h, c, snr, out, sign in near[:3])
    else:
        said += f"no cross-peak ({MAP_SNR:g} times the noise above its surroundings, and standing out of its row and column)"
    limit = map_limit(store, data, found)
    return said + (f". A box of this size holds such a cross-peak at {100 * _chance(x, y, peaks, within_h, within_c):.0f} % of random "
                   "places of this map: weigh a hit by that.") + (" " + limit if limit else "")


def _predicted_pairs(data: dict, smiles: str, counted: bool = False, kinds: bool = False) -> list:
    """The predicted HSQC cross-peaks [1H, 13C] of a structure (``multispectral.hc_signals``), [] where none can be had;
    ``counted``: each with the hydrogens it stands for, [1H, 13C, hydrogens]; ``kinds``: each with the hydrogens on
    one of its carbons, [1H, 13C, 1 to 3] (a cross-peak of two equivalent CH carbons stands for 2 H, and is a CH)."""
    from . import consult
    from .multispectral import hc_signals
    from .processing import normalize_solvent

    predict = consult._predictor()
    if predict is None:
        return []
    solvent = normalize_solvent(next((item["solvent"] for item in data["spectra"]), "chloroform"))
    for text in dict.fromkeys((smiles, consult._one_isomer(smiles))):
        try:
            entry = next(iter(((predict([text], solvent) or {}).get("predicted") or {}).values()), None)
        except Exception:
            entry = None
        if entry and entry.get("molecule", {}).get("molblock"):
            try:
                if kinds:
                    from rdkit import Chem
                    molecule = Chem.MolFromMolBlock(entry["molecule"]["molblock"], removeHs=False)
                    index = {atom_id: place for place, atom_id in enumerate(entry["molecule"].get("atom_ids") or [])}
                    return [[float(position[0]), float(position[1]), molecule.GetAtomWithIdx(index[carbons[0]]).GetTotalNumHs(includeNeighbors=True)]
                            for position, carbons, _ in hc_signals(entry["molecule"], entry["source"], atoms=True)]
                if counted:
                    return [[float(position[0]), float(position[1]), len(hydrogens)]
                            for position, _, hydrogens in hc_signals(entry["molecule"], entry["source"], atoms=True)]
                return [list(map(float, pair)) for pair in hc_signals(entry["molecule"], entry["source"])]
            except Exception:
                return []
    return []


def map_limit(store, data, found=None) -> str:
    """One sentence on what the HSQC can show, in hydrogens of the compound the amounts are relative to: its own
    cross-peaks' heights above their surroundings per hydrogen (the middle one), and from that the least amount of a
    CH3 and of a CH that would stand ``MAP_SNR`` times the noise. "" where that compound has no cross-peak to read.
    "Not seen" in a map says little until this is said (an independent analysis worked it out first: 0.05 H of a CH2
    gave 5 to 7 times the noise)."""
    import numpy as np

    from . import consult
    try:
        found = found or _hsqc(data)
        tube = next(iter((consult._produced("tubes", "current", store) or {}).get("tubes", [])), None) or {}
        unit = next((item for item in data["listed"] if item["id"] == (tube.get("reference") or {}).get("id")), None)
        if unit is None:
            return ""
        peaks = _map_peaks(store, found)[3]
        each = []
        for h, c, hydrogens in _predicted_pairs(data, unit["smiles"], counted=True):
            near = max((peak for peak in peaks if abs(peak[0] - h) <= CANDIDATE_H and abs(peak[1] - c) <= CANDIDATE_C), key=lambda peak: peak[3], default=None)
            if near and hydrogens:
                each.append(near[3] / hydrogens)
        if not each:
            return ""
        per = float(np.median(each))
        return (f"What {found['label']} can show: one hydrogen of {unit['label']} (the compound the amounts are relative to) stands {per:.0f} times "
                f"the noise above its surroundings, so a cross-peak ({MAP_SNR:g} times) needs about {MAP_SNR / per:.2g} H per {unit['label']}: "
                f"a CH3 shows from {MAP_SNR / per / 3:.2g} of it, a CH from {MAP_SNR / per:.2g}. Less than that is not seen, present or not.")
    except Exception:   # a sentence of help, never a failure of the tool that carries it
        return ""


def _pairs_in_map(store, data, smiles, own: str = "") -> str:
    """One line: a structure's predicted C-H pairs looked up in the HSQC, with what chance alone would find; "" without
    an HSQC or a prediction. A cross-peak the app has assigned to a listed compound is said to be that compound's and
    is not counted as found, unless the structure is that compound (``own``, its label): a small by-product's two
    ring C-H pairs landed on the main product's cross-peaks, 140 times the noise, and read as support."""
    try:
        found = _hsqc(data)
    except ValueError:
        return ""
    pairs = _predicted_pairs(data, smiles)[:MOST_PAIRS]
    if not pairs:
        return ""
    x, y, _, peaks = _map_peaks(store, found)
    taken = [(peak["ppm"], peak["ppm2"], peak["assigned"]) for peak in found.get("peaks") or [] if peak.get("assigned") and peak.get("ppm2") is not None]
    said, hits, others = [], 0, 0
    for h, c in pairs:
        near = min((peak for peak in peaks if abs(peak[0] - h) <= CANDIDATE_H and abs(peak[1] - c) <= CANDIDATE_C),
                   key=lambda peak: abs(peak[0] - h) / CANDIDATE_H + abs(peak[1] - c) / CANDIDATE_C, default=None)
        whose = next((labels for ppm, ppm2, labels in taken if near and abs(ppm - near[0]) <= CROSS_H and abs(ppm2 - near[1]) <= 1.), [])
        theirs = bool(whose) and own not in whose
        hits += near is not None and not theirs
        others += theirs
        said.append(f"{h:.2f}/{c:.1f}: " + (f"{near[0]:.2f}/{near[1]:.1f} ({near[3]:.0f}x" + (f", assigned to {', '.join(whose[:3])}" if theirs else "") + ")"
                                             if near else "none"))
    chance = _chance(x, y, peaks, CANDIDATE_H, CANDIDATE_C)
    return (f"Predicted C-H pairs in {found['label']} HSQC (a cross-peak within {CANDIDATE_H:g} and {CANDIDATE_C:g} ppm, times the noise above its surroundings): "
            + "; ".join(said) + f". {hits} of {len(pairs)} at a cross-peak no listed compound has"
            + (f", {others} at one a listed compound has (no support)" if others else "")
            + f"; chance alone would find about {chance * len(pairs):.1f} ({100 * chance:.0f} % a place in this map).")


def cleavage_pairs(smiles: str) -> list[tuple[str, str]]:
    """The two pieces of a structure for each of its single bonds outside a ring, each end capped with hydrogen:
    what one bond cleavage makes together, in equal amounts (the larger piece first, each pair once)."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(smiles or ""))
    found = {}
    if mol is None:
        return []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        broken = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True)
        parts = []
        for part in Chem.GetMolFrags(broken, asMols=True):
            capped = Chem.ReplaceSubstructs(part, Chem.MolFromSmarts("[#0]"), Chem.MolFromSmiles("[H]"), replaceAll=True)[0]
            try:
                parts.append(Chem.MolToSmiles(Chem.RemoveHs(capped)))
            except Exception:   # a piece RDKit cannot write is no proposal
                parts = []
                break
        if len(parts) == 2:
            parts.sort(key=lambda text: (-Chem.MolFromSmiles(text).GetNumHeavyAtoms(), text))
            found[tuple(parts)] = None
    return list(found)


def _units_held(substrate: str, compound: str, inputs) -> int:
    """How many times a compound holds a starting material's group (``tubes._holds``: most of its heavy atoms in one
    piece, its own atoms among them): the places its common substructure sits in the compound without sharing an atom.
    A product of two arylations holds the arene twice."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS

    from . import tubes
    if not tubes._holds(substrate, compound, inputs):
        return 0
    first, second = Chem.MolFromSmiles(substrate), Chem.MolFromSmiles(compound)
    found = rdFMCS.FindMCS([first, second], timeout=2, ringMatchesRingOnly=True, completeRingsOnly=True)
    pattern = Chem.MolFromSmarts(found.smartsString) if found.numAtoms else None
    taken, count = set(), 0
    for match in second.GetSubstructMatches(pattern, maxMatches=50) if pattern is not None else []:
        if not taken & set(match):
            taken |= set(match)
            count += 1
    return max(count, 1)


def _atoms(smiles: str) -> dict:
    from rdkit import Chem
    counts = {}
    for atom in Chem.AddHs(Chem.MolFromSmiles(smiles)).GetAtoms():
        counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
    return counts


def _formula(counts: dict) -> str:
    order = [name for name in ("C", "H") if counts.get(name)] + sorted(name for name in counts if name not in ("C", "H") and counts[name])
    return "".join(name + (str(counts[name]) if counts[name] > 1 else "") for name in order)


def ledger_lines(store, data, entries) -> list[str]:
    """The units of each starting material in a set of compounds with amounts (``entries``: (name, SMILES, amount), one
    unit for all): for each starting material of the scheme the amount of its group that the compounds hold, a compound
    that holds two counted twice; then what the compounds made from them have lost or gained against the starting
    materials they hold (the atoms a step releases: the leaving group's ledger). [] without a scheme or amounts.
    An independent analysis closed its aryl units to 83 % of the loading and found its released cyanide this way."""
    from rdkit import Chem

    reaction = (store.list("reaction") or [{}])[-1]
    inputs = [text for text in dict.fromkeys(reaction.get("reactants") or []) if text and Chem.MolFromSmiles(text) is not None]
    entries = [(name, smiles, float(amount)) for name, smiles, amount in entries if amount and Chem.MolFromSmiles(str(smiles or "")) is not None]
    if not inputs or not entries:
        return []
    labels = {Chem.CanonSmiles(item["smiles"]): item["label"] for item in data["listed"] if Chem.MolFromSmiles(item["smiles"] or "") is not None}
    named = {text: labels.get(Chem.CanonSmiles(text), text) for text in inputs}
    held = {(substrate, smiles): _units_held(substrate, smiles, inputs) for substrate in inputs for _, smiles, _ in entries}
    lines = []
    for substrate in inputs:
        terms = [(name, amount, held[substrate, smiles]) for name, smiles, amount in entries if held[substrate, smiles]]
        lines.append(f"units of {named[substrate]}: " + (" + ".join(f"{name} {amount:.3g}" + (f" x {count}" if count > 1 else "") for name, amount, count in terms)
                                                        + f" = {sum(amount * count for _, amount, count in terms):.3g}" if terms else "in none of them"))
    changes = {}   # (lost, gained) -> [(name, amount)]: what a compound made from the inputs it holds differs from them by
    own = {Chem.CanonSmiles(text) for text in inputs}
    for name, smiles, amount in entries:
        parts = [(substrate, held[substrate, smiles]) for substrate in inputs if held[substrate, smiles]]
        if not parts or Chem.CanonSmiles(smiles) in own:
            continue
        before, after = {}, _atoms(smiles)
        for substrate, count in parts:
            for symbol, number in _atoms(substrate).items():
                before[symbol] = before.get(symbol, 0) + number * count
        lost = {symbol: before.get(symbol, 0) - after.get(symbol, 0) for symbol in set(before) | set(after)}
        key = (_formula({symbol: number for symbol, number in lost.items() if number > 0}),
               _formula({symbol: -number for symbol, number in lost.items() if number < 0}))
        if key != ("", ""):
            changes.setdefault(key, []).append((name, amount))
    for (lost, gained), who in changes.items():
        lines.append("against the starting materials they hold, " + ", ".join(f"{name} ({amount:.3g})" for name, amount in who)
                     + (f" lost {lost}" if lost else "") + (" and" if lost and gained else "") + (f" gained {gained}" if gained else "")
                     + f" each: {sum(amount for _, amount in who):.3g} of that in all")
    return lines


def unit_ledger(store, data, amounts) -> str:
    listed = {item["label"]: item for item in data["listed"]}
    entries = []
    for item in amounts or []:
        text = str(item.get("compound") or "").strip()
        known = listed.get(text.upper())
        entries.append((known["label"] if known else text, known["smiles"] if known else text, item.get("amount")))
    lines = ledger_lines(store, data, entries)
    if not lines:
        raise ValueError("Give compounds (labels or SMILES) with amounts in one unit; the scheme must draw its starting materials.")
    return ("The units of each starting material in the compounds given, in the unit of their amounts (compare with what was charged; a "
            "sum above the loading means a compound counted twice or an amount too high):\n" + "\n".join(lines))


def partners_of(store, data, compound) -> str:
    import re

    from rdkit import Chem

    from . import consult

    text = str(compound).strip()
    listed = next((item for item in data["listed"] if item["label"] == text.upper()), None)
    smiles = listed["smiles"] if listed else text
    pairs = cleavage_pairs(smiles)
    if not pairs:
        raise ValueError("Give a listed compound's label (C3) or one complete SMILES with a bond outside a ring.")
    by_smiles = {consult._canonical(item["smiles"]): item for item in data["listed"]}
    sample = (store.list("analysis") or [{}])[-1].get("sample_id")
    table = consult._produced("signal_table", "table", store, sample) or {}
    open_items = [item for spectrum in table.get("spectra") or [] for item in spectrum.get("items") or [] if not item.get("owner")]
    claimed = consult._produced("claims", "claimed", store, sample) or {}
    open_items = [item for item in open_items if not claimed.get(item["id"])]
    checked = 0
    try:   # every piece worth a look, predicted in one request (each asked for below is then kept)
        from .processing import normalize_solvent
        predict = consult._predictor()
        wanted = [piece for pair in pairs for piece in pair if consult._canonical(piece) not in by_smiles
                  and (Chem.MolFromSmiles(piece) is not None and Chem.MolFromSmiles(piece).GetNumHeavyAtoms() >= LEAST_PIECE)][:MOST_PIECES]
        if predict is not None and wanted:
            predict(wanted, normalize_solvent(next((item["solvent"] for item in data["spectra"]), "chloroform")))
    except Exception:
        pass

    def said(piece):
        nonlocal checked
        mol = Chem.MolFromSmiles(piece)
        known = by_smiles.get(consult._canonical(piece))
        if known:
            return f"{piece} = {known['label']} on the list ({known['word'] or 'not compared'})"
        if mol is None or mol.GetNumHeavyAtoms() < LEAST_PIECE:
            return f"{piece} (too small to look for)"
        if checked >= MOST_PIECES:
            return f"{piece} (not checked: more than {MOST_PIECES} pieces)"
        checked += 1
        predicted = predict_shifts(store, data, piece)
        proton = next((line for line in predicted.splitlines() if line.startswith("1H")), "")
        shifts = sorted({float(value) for value in re.findall(r"(?<![\d.])(\d{1,2}\.\d{2,3})(?!\d)", proton.split(":", 1)[-1])}, reverse=True)
        near, met = [], set()   # ten shifts of one ring at one unclaimed triplet are one signal met, not ten
        for shift in shifts:
            item = min(open_items, key=lambda item: abs(item["ppm"] - shift), default=None)
            if item is not None and abs(item["ppm"] - shift) <= NEAR_CHECK_PPM:
                near.append(f"{shift:.2f} -> {item['ppm']:.3f} {item.get('multiplicity') or '?'}")
                met.add(item["id"])
        line = f"{piece}: " + (f"{len(near)} of {len(shifts)} predicted 1H shifts have an unclaimed signal within {NEAR_CHECK_PPM:g} ppm, "
                               f"{len(met)} different signal{'' if len(met) == 1 else 's'}"
                               + (f" ({'; '.join(near[:6])})" if near else "") if shifts else "its shifts could not be predicted")
        maps = _pairs_in_map(store, data, piece)
        return line + (". " + maps if maps else "")

    lines = [f"{listed['label'] + ' ' if listed else ''}{smiles}: what breaking one bond outside a ring would make, each end capped with "
             f"hydrogen ({len(pairs)} bond{'' if len(pairs) == 1 else 's'}). The two pieces of one line form together, in equal amounts."]
    for number, (first, second) in enumerate(pairs, 1):
        lines.append(f"{number}. {said(first)}\n   with {said(second)}")
    lines.append("A piece is a proposal, never a result: most pieces are in no tube. Record one only on signals of its own; where both "
                 "pieces of a line are there in like amounts, each supports the other.")
    return "\n".join(lines)


def subtracted(store, data, spectrum) -> str:
    from . import conditioning
    from .processed_spectra import effective_experiment

    found = _spectrum(data, spectrum)
    lines = [f"{spectrum} {found['kind']}: {_reference(store, found)}."]
    if found["isotopes"] not in (["1H"], ["13C"]):
        return lines[0] + " The medium is subtracted from 1H and 13C spectra only; nothing was taken from this one."
    from . import consult
    axes, values, _ = consult._arrays(store, found["experiment_id"])
    experiment = effective_experiment(store, store.get("experiment", found["experiment_id"]))
    result = conditioning.condition_spectrum(store, axes[0], values, experiment, conditioning.inputs(store, experiment))
    noise = float(result["noise"]) or 1.
    taken = result.get("subtracted") or []
    lines.append(f"{len(taken)} lines of the medium were fitted and subtracted before the peaks were picked"
                 + (" (read what is left with read_trace, residual true):" if taken else "."))
    for line in sorted(taken, key=lambda line: -line["ppm"]):
        satellites = line.get("satellites_ppm") or []
        lines.append(f"{line['ppm']:.4f} ppm: {line.get('owner') or 'the medium'}" + (f" ({line['environment']})" if line.get("environment") else "")
                     + f", {line['height'] / noise:.0f} times the noise" + (f", width {line['width_hz']:.2f} Hz" if line.get("width_hz") else "")
                     + (", 13C satellites at " + " and ".join(f"{ppm:.4f}" for ppm in satellites) if satellites else "")
                     + (f", misfit at its top {line['misfit'] / noise:.1f} times the noise" if isinstance(line.get("misfit"), (int, float)) else ""))
    hidden = result.get("hidden") or []
    if hidden:
        lines.append("Hidden by the medium's misfit, where a peak must stand higher to be picked: "
                     + "; ".join(f"{high:.3f} to {low:.3f} ppm ({floor / noise:.0f} times the noise)" for low, high, floor in hidden))
    return "\n".join(lines)


def list_components(store, data, timepoint) -> str:
    from . import consult

    run = _run(data, timepoint)
    parts = next((item["components"] for item in consult._components(store, data) if item["timepoint"] == run["timepoint"]), [])
    if not parts:
        return f"No components were read for {run['timepoint']}."
    elements = data.get("elements") or ["C", "H", "N", "O"]
    lines = [f"{run['timepoint']}: {len(parts)} components (one per compound the run shows; ions that recur through the run are background)"]
    for part in parts:
        listed = consult._listed_mass(part, data["listed"])
        lines.append(consult._component_line(part, elements, run["tolerance_da"]) + (f" · the mass of {listed}" if listed else "")
                     + (" · background" if part.get("background") else "")
                     + (f" · a common contaminant: {part['contaminant']}" if part.get("contaminant") else ""))
    return "\n".join(lines)


def _around(retention_time_min, half_width_min) -> tuple[float, float]:
    when, half = float(retention_time_min), abs(float(half_width_min))
    return when - half, when + half


def mass_spectrum(store, data, timepoint, retention_time_min, polarity, half_width_min, background=True) -> str:
    import numpy as np

    from .lcms import stretch_spectrum

    run = _run(data, timepoint)
    saved = _saved(store, run)
    detectors = [item for item in saved["detectors"] if item["kind"] == "MS" and item.get("polarity") in (None, polarity)]
    if not detectors:
        return f"No {polarity} mode mass signal was kept for {run['timepoint']}."
    start, end = _around(retention_time_min, half_width_min)
    delay = (saved.get("run") or {}).get("delay_min")
    lines = []
    for detector in detectors:
        spectrum, averaged, beside = stretch_spectrum(detector["time_min"], detector["data"], start, end, background=bool(background))
        labels, top = np.asarray(detector["labels"], dtype=float), float(spectrum.max())
        lines.append(f"{polarity} mass spectrum of {run['timepoint']}, {start:.3f} to {end:.3f} min on the MS detector's clock"
                     + (f" (it reads {delay:+.3f} min after the UV)" if delay is not None else "")
                     + f": the mean of {averaged} spectra" + (f" less the mean of {beside} beside the stretch" if beside else ", no background taken")
                     + "; heights with the tallest = 100")
        if top <= 0:
            lines.append("no ion stands above the background there")
            continue
        kept = [index for index in np.argsort(-spectrum)[:MOST_IONS] if spectrum[index] >= LEAST_ION * top]
        lines.append(", ".join(f"{labels[index]:.1f} ({100 * spectrum[index] / top:.0f})" for index in sorted(kept)))
    return "\n".join(lines)


def _array(store, run):
    array = _saved(store, run).get("array")
    if array is None:
        raise ValueError(f"No diode-array spectra were kept for {run['timepoint']}.")
    return array


def uv_spectrum(store, data, timepoint, retention_time_min, half_width_min) -> str:
    import numpy as np
    from scipy.signal import find_peaks

    from .lcms import stretch_spectrum

    run = _run(data, timepoint)
    array = _array(store, run)
    start, end = _around(retention_time_min, half_width_min)
    spectrum, averaged, background = stretch_spectrum(array["time_min"], array["data"], start, end)
    labels, top = np.asarray(array["labels"], dtype=float), float(spectrum.max())
    if top <= 0:
        return f"Nothing absorbs above the background between {start:.3f} and {end:.3f} min in {run['timepoint']}."
    found, _ = find_peaks(spectrum, prominence=.03 * top)
    thin = max(1, int(np.ceil(len(labels) / 80)))
    return (f"UV spectrum of {run['timepoint']}, {start:.3f} to {end:.3f} min on the UV detector's clock: the mean of {averaged} spectra"
            + (f" less the mean of {background} beside the stretch" if background else ", no background taken")
            + "; absorbance with the largest = 100\nMaxima: "
            + (", ".join(f"{labels[index]:.0f} nm ({100 * spectrum[index] / top:.0f})" for index in found) or "none inside the range")
            + "\nnm (absorbance): " + ", ".join(f"{labels[index]:.0f} ({100 * spectrum[index] / top:.0f})" for index in range(0, len(labels), thin)))


def uv_trace(store, data, timepoint, wavelength_nm, calibrant_min=None, calibrant_amount=None) -> str:
    from .lcms import chromatogram_peaks, wavelength_trace

    run = _run(data, timepoint)
    time, signal = wavelength_trace(_array(store, run), float(wavelength_nm))
    found = chromatogram_peaks(time, signal)["peaks"]
    lines = [f"UV chromatogram of {run['timepoint']} at {float(wavelength_nm):.0f} nm (4 nm band, no reference wavelength): {len(found)} peaks; "
             "area shares are of the peaks at this wavelength and measure no amount"]
    unit = None
    if calibrant_min is not None and calibrant_amount is not None:
        calibrant = min(found, key=lambda peak: abs(peak["retention_time_min"] - float(calibrant_min)), default=None)
        if calibrant is None or abs(calibrant["retention_time_min"] - float(calibrant_min)) > SAME_PEAK_MIN or not calibrant["area"]:
            raise ValueError(f"No UV peak at {float(calibrant_min):.2f} min at this wavelength to calibrate on; the peaks are at "
                             + (", ".join(f"{peak['retention_time_min']:.2f}" for peak in found) or "no time") + " min.")
        unit = float(calibrant_amount) / calibrant["area"]
        lines[0] += (f". Amounts: area times {float(calibrant_amount):g} over the area of the peak at {calibrant['retention_time_min']:.3f} min; "
                     "right for a compound that absorbs here as that one does (the same chromophore), an estimate otherwise")
    lines += [f"{peak['retention_time_min']:.3f} min ({peak['start_min']:.2f} to {peak['end_min']:.2f}): area {peak['area']:.4g}, "
              f"{100 * peak['area_fraction']:.1f}% of the peak area, height {peak['height']:.4g}, {peak['times_ripple']:.0f} times the ripple"
              + (f", amount {unit * peak['area']:.3g}" if unit else "") for peak in found]
    return "\n".join(lines)


def amounts(store, data) -> str:
    from . import consult
    from .tubes import amount_text

    record = consult._produced("tubes", "current", store) or {}
    labels, standard = {item["id"]: item["label"] for item in data["listed"]}, record.get("standard_id")
    lines = []
    for tube in record.get("tubes", []):
        measured = tube.get("measured")
        if not measured:
            continue
        unit = (f"{labels.get(standard, 'the chosen compound')} = 1" if standard
                else "the largest compound = 1, as no compound is set to 1, so tubes cannot be compared")
        spectrum = next((item for item in data["spectra"] if item["experiment_id"] == tube.get("experiment_id")), None)
        lines.append((f"{spectrum['timepoint']}, from {spectrum['label']}" if spectrum else "A tube") + f" ({unit}; ratios of 1H integrals per "
                     "hydrogen, the median over each compound's own signals, with their range):")
        for row in measured["rows"]:
            uv = (row.get("uv") or {}).get("per_standard")
            lines.append(f"  {labels.get(row['id']) or 'a compound no longer listed'}: {amount_text(row)}"
                         + (f"; by UV {uv:.2f} ({row['uv'].get('note') or 'calibrated on ' + str(row['uv'].get('calibrant'))})" if uv is not None else "")
                         + ("; " + "; ".join(row["flags"]) if row.get("flags") else ""))
        lines += [f"  {text}" for text in tube.get("warnings") or []]
    for entry in consult._produced("tubes", "balance", store) or []:
        said = [group["sentence"] for group in entry.get("groups") or [] if group.get("sentence")]
        if said:
            lines.append(f"Balance per group in {entry.get('name') or 'the tube'} (against {entry.get('basis') or 'the reference'}): " + " ".join(said))
    return "\n".join(lines) or "The app measured no amounts: they need a 1H spectrum and predicted shifts of the listed compounds."


def explain_mass(store, data, neutral_mass) -> str:
    from . import candidate_pool

    from .result_text import WORDS
    flask = candidate_pool.flask(store, [item["smiles"] for item in data["listed"] if item["word"] == WORDS["found"]])   # no names: this is sent
    tolerance = next((run["tolerance_da"] for run in data["lcms"]), .3)
    found = candidate_pool.compositions(float(neutral_mass), flask, tolerance)
    if not found:
        return f"No sum of the flask's units gives {float(neutral_mass):.1f} within {tolerance:g}."
    lines = ["Sums of the flask's units and what they reach by elementary steps. Leads, not evidence: at unit resolution several "
             "sums fit most masses by chance."]
    for composition in found:
        lines.append(f"M {composition['mass']:.1f} = {composition['text']} ({composition.get('formula', '')}, {composition['error_da']:+.2f} off)")
        try:
            reached = candidate_pool.explain(composition, flask)[:3]
        except Exception:   # the search failing on one composition leaves the others
            reached = []
        lines += [f"  by mechanism: {item['smiles']}: " + "; ".join(item.get("steps") or []) for item in reached]
    return "\n".join(lines)


def map_table(store, data) -> str:
    from . import connectivity, sheet

    sample = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    found = connectivity.read(store, sample, data, sheet.labels(store))
    if not found:
        return "There is no HSQC of the reaction timepoint: no C-H table."
    against = connectivity.contradiction_lines(found)
    return "\n".join([f"The C-H table of the reaction timepoint ({len(found['rows'])} HSQC cross-peaks; maps "
                      f"read: {', '.join(found['maps'])}):"] + connectivity.lines(found, most=None)
                     + (["Claims the edited HSQC contradicts:"] + against if against else []))


def stack_1h(store, data, low_ppm, high_ppm, reference_low_ppm=None, reference_high_ppm=None) -> str:
    import numpy as np

    from . import spectrum_view

    low, high = sorted((float(low_ppm), float(high_ppm)))
    reference = sorted((float(reference_low_ppm), float(reference_high_ppm))) if reference_low_ppm is not None and reference_high_ppm is not None else None
    spectra = [spectrum for spectrum in data["spectra"] if spectrum["isotopes"] == ["1H"]]
    if not spectra:
        raise ValueError("There is no 1H spectrum in this experiment.")

    def area(x, y, a, b):   # a straight baseline through the three points at each end of the window
        inside = np.flatnonzero((x >= a) & (x <= b))
        if len(inside) < 8:
            return None
        ends = np.r_[inside[:EDGE_POINTS], inside[-EDGE_POINTS:]]
        line = np.polyval(np.polyfit(x[ends], y[ends], 1), x[inside])
        return float(np.trapezoid(y[inside] - line, x[inside]))

    lines, traces = [f"Every 1H spectrum of the experiment, {high:.3f} to {low:.3f} ppm"
                     + (f"; the window's integral as a ratio to {reference[1]:.3f} to {reference[0]:.3f} ppm of the same spectrum" if reference else "")
                     + ". Picked peaks: shift (height over that spectrum's noise)."], []
    for spectrum in spectra:
        x, y, noise, mhz = _trace(store, spectrum)
        if not ((x >= low) & (x <= high)).any():
            lines.append(f"{spectrum['label']} ({spectrum['timepoint']}): does not cover the window")
            continue
        picked = [f"{peak['ppm']:.3f} ({float(np.interp(peak['ppm'], x, y)) / noise:.0f})" for peak in spectrum["peaks"] if low <= peak["ppm"] <= high]
        said = f"{spectrum['label']} ({spectrum['timepoint']}, {spectrum.get('frequency_mhz') or mhz or '?'} MHz): " + (", ".join(picked) or "no picked peak")
        if reference:
            window, base = area(x, y, low, high), area(x, y, *reference)
            said += f"; ratio {window / base:.3g}" if window is not None and base else "; ratio not measured (the reference window is empty or outside the spectrum)"
        lines.append(said)
        traces.append((x, y, f"{spectrum['label']} {spectrum['timepoint']}"))
    _PICTURE.png = spectrum_view.stack_png(traces, low, high, f"Every 1H spectrum, {high:.3f} to {low:.3f} ppm.")
    lines.append("A picture of the stack follows.")
    return "\n".join(lines)


CODE_SECONDS = 60.          # wall clock of one run_python call: a dozen scipy fits or a stack of a dozen tubes takes seconds;
                            # past a minute it is more likely a loop that never ends, and the run's tools wait on it
MOST_CODE_OUTPUT = 1_000_000   # bytes the code may print before it is stopped; the model reads the first MOST_DETAILED
MOST_FIGURE_BYTES = 3_000_000  # a figure.png larger than this, or wider or taller than MOST_FIGURE_PIXELS,
MOST_FIGURE_PIXELS = 4000      # is not sent (the API takes 5 MB and 8000 px)
# A picture is sent at most this area: it costs width x height / 750 tokens, written to the cache once and read by every
# later request. Live runs drew 0.3-1.4 MP (16 x 13 in at 70 dpi is 1.0 MP); the overview is 1.28 MP.
MOST_SENT_PIXELS = 1_150_000
CODE_ENVIRONMENT = ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
                    "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "LANG", "LC_ALL", "NUMBER_OF_PROCESSORS",
                    "PROCESSOR_ARCHITECTURE", "OS")   # all the child keeps of the app's environment: no key, token or proxy


def _code_folder(store, data, folder, residual: bool = False, assigned: bool = True) -> list[dict]:
    """Each spectrum of the packet as arrays in ``folder``, with ``spectra.json`` (``run_python``'s description); returns
    its entries. Each entry also says the spectrum's ``role`` (its tube's: the reaction, a reference tube...), and the
    ``referencing``: the arrays are on the axis the app compares on (referenced on the NMR solvent by processing), and
    ``offset_ppm`` is what the app's comparison adds on top to put ``anchor`` on its measured shifts. A 1D spectrum's
    ``acquisition`` says whether its integrals compare (``acquisition_settings``).

    ``residual`` (the Analysis's workspace, ``workspace.build``): a 1H or 13C spectrum's ``<label>.residual.npy`` as
    well, what is left after the app subtracted the medium's lines, on the same axis, and ``conditioning``: the lines
    taken off and the regions their misfit hides. ``assigned`` False leaves out which listed compound the app gave each
    peak: the workspace keeps that, a conclusion of the app's, in its file of the app's guess."""
    import json

    import numpy as np

    from . import consult

    tubes = {record["sample_id"]: record for record in store.list("tube")}
    samples = {item["id"]: item.get("sample_id") for item in store.list("experiment")}
    index = []
    for found in data["spectra"]:
        label = found["label"]
        reference = _reference_entry(store, found)
        entry = {"label": label, "kind": found["kind"], "isotopes": found["isotopes"], "timepoint": found.get("timepoint"),
                 "role": (tubes.get(samples.get(found["experiment_id"])) or {}).get("role") or "reaction",
                 "solvent": found.get("solvent"), "frequency_mhz": found.get("frequency_mhz"),
                 "referencing": {"offset_ppm": {isotope: value for isotope, value in (reference.get("offset_ppm") or {}).items() if value},
                                 "anchor": reference.get("anchor") or "none"},
                 "peaks": [{"ppm": peak["ppm"], **({"ppm2": peak["ppm2"]} if peak.get("ppm2") is not None else {}),
                            **({"assigned": peak.get("assigned") or []} if assigned else {})} for peak in found["peaks"]]}
        acq = (store.get("experiment", found["experiment_id"]) or {}).get("acquisition")
        if len(found["isotopes"]) == 1:
            entry["acquisition"] = acquisition_settings(acq, found["kind"])
        elif isinstance(acq, dict):
            compact = {}
            if acq.get("scans"):
                compact["scans"] = int(acq["scans"])
            if acq.get("relaxation_delay_s") is not None and acq.get("acquisition_time_s") is not None:
                compact["repetition_s"] = round(float(acq["relaxation_delay_s"]) + float(acq["acquisition_time_s"]), 2)
            elif acq.get("relaxation_delay_s") is not None:
                compact["repetition_s"] = round(float(acq["relaxation_delay_s"]), 2)
            if acq.get("mixing_time_s"):
                compact["mixing_time_s"] = float(acq["mixing_time_s"])
            if acq.get("pulse_program"):
                compact["pulse_program"] = str(acq["pulse_program"])
            if compact:
                entry["acquisition"] = compact
        try:
            if len(found["isotopes"]) == 1:
                x, y, noise, _ = _trace(store, found)
                axes = [x]
            else:
                axes, y, noise = consult._arrays(store, found["experiment_id"])
            # a map in single precision: two 600 MHz maps of a real crude were 268 MB in double, and the noise is far above its last digit
            np.save(folder / f"{label}.npy", np.asarray(y, dtype=np.float32 if len(axes) == 2 else float))
            for name, axis in zip(("x", "y"), axes):
                np.save(folder / f"{label}.{name}.npy", np.asarray(axis, dtype=float))
            entry["noise"] = float(noise)
            if residual and found["isotopes"] in (["1H"], ["13C"]):
                entry.update(_conditioned(store, found, folder, x))
        except Exception as error:   # one unreadable spectrum leaves the others usable
            entry["error"] = f"not written: {error}"
        index.append(entry)
    (folder / "spectra.json").write_text(json.dumps({"spectra": index}, indent=1), encoding="utf-8")
    return index


def acquisition_settings(record, kind: str) -> dict:
    """What decides whether a 1D spectrum's integrals compare, from the experiment's acquisition record: ``{"repetition_s",
    "scans", and for 1H "pulse_degrees" and "says" (the app's sentence on how low a slowly relaxing proton reads,
    ``amounts.quantitative``)}``, or ``{"says"}`` alone where the file records no relaxation delay."""
    from . import amounts

    record = record or {}
    judged = amounts.quantitative(record)
    if judged is None:
        return {"says": "not recorded in the file: whether slowly relaxing protons read low is not known"}
    made = {"repetition_s": round(judged["repetition_s"], 1)}
    if record.get("scans"):
        made["scans"] = int(record["scans"])
    if kind == "1H":   # the flip angle is read from a 1H pulse program's name (zg30); a 13C one's (zgpg30) reads otherwise
        made.update(pulse_degrees=round(judged["flip_degrees"]), says=judged["text"])
    return made


def _conditioned(store, found, folder, x) -> dict:
    """What the medium's subtraction left of a 1D spectrum, written as ``<label>.residual.npy`` on the axis ``x``, and
    ``{"residual_noise", "conditioning": {"subtracted": [{ppm, owner, height_over_noise, satellites_ppm}], "hidden":
    [[low, high, floor over the noise]]}}``; ``{}`` where the app subtracted nothing."""
    import numpy as np

    from . import conditioning, consult
    from .processed_spectra import effective_experiment

    axes, values, _ = consult._arrays(store, found["experiment_id"])
    experiment = effective_experiment(store, store.get("experiment", found["experiment_id"]))
    result = conditioning.condition_spectrum(store, axes[0], values, experiment, conditioning.inputs(store, experiment))
    taken = result.get("subtracted") or []
    if not taken:
        return {}
    noise = float(result["noise"]) or 1.
    order = np.argsort(result["axis"])
    left = np.interp(x, np.asarray(result["axis"], dtype=float)[order], np.asarray(result["residual"], dtype=float)[order])
    np.save(folder / f"{found['label']}.residual.npy", left)
    return {"residual_noise": noise, "conditioning": {
        "subtracted": [{"ppm": round(line["ppm"], 4), "owner": line.get("owner") or "the medium", "height_over_noise": round(line["height"] / noise),
                        "satellites_ppm": [round(ppm, 4) for ppm in line.get("satellites_ppm") or []]} for line in taken],
        "hidden": [[round(low, 3), round(high, 3), round(floor / noise, 1)] for low, high, floor in result.get("hidden") or []]}}


def _figure(path) -> tuple[bytes | None, str]:
    """(the PNG at ``path`` if it may be sent, else None; a sentence for the model)."""
    import struct

    if not path.is_file():
        return None, ""
    png = path.read_bytes()
    if png[:8] != b"\x89PNG\r\n\x1a\n" or len(png) < 24:
        return None, "figure.png is not a PNG and was not sent."
    width, height = struct.unpack(">II", png[16:24])
    if len(png) > MOST_FIGURE_BYTES or max(width, height) > MOST_FIGURE_PIXELS:
        return None, (f"figure.png ({width} x {height} px, {len(png) / 1e6:.1f} MB) is too large to send: save it at most "
                      f"{MOST_FIGURE_PIXELS} px and {MOST_FIGURE_BYTES / 1e6:g} MB (dpi 100 suits).")
    return fit_picture(png), "The picture saved as figure.png follows."


def fit_picture(png: bytes) -> bytes:
    """``png`` scaled down to ``MOST_SENT_PIXELS`` where it is larger; as it came where it is smaller or not readable."""
    import io

    from PIL import Image
    try:
        image = Image.open(io.BytesIO(png))
        width, height = image.size
    except Exception:   # not a picture PIL reads: sent as it is, the API says what it makes of it
        return png
    if width * height <= MOST_SENT_PIXELS:
        return png
    factor = (MOST_SENT_PIXELS / (width * height)) ** .5
    smaller = io.BytesIO()
    image.resize((int(width * factor), int(height * factor)), Image.LANCZOS).save(smaller, "PNG")
    return smaller.getvalue()


def run_python(store, data, code) -> str:
    """Run the model's Python on copies of this experiment's spectra (``_code_folder``) in a fresh temporary folder,
    deleted afterwards with its interpreter (``run_code``)."""
    import tempfile
    from pathlib import Path

    if not isinstance(code, str) or not code.strip():
        raise ValueError("Give the Python source as code.")
    with tempfile.TemporaryDirectory(prefix="sh-code-", ignore_cleanup_errors=True) as name:
        _code_folder(store, data, Path(name))
        try:
            return run_code(Path(name), code)
        finally:
            stop_code(Path(name))


# The child's loop: from its folder, with that folder and the app's own package on its path (``-I`` puts neither
# there), so ``import app`` reads the workspace's helper and the helper the same code the app runs. Each line on its
# stdin runs code.py in one namespace that lives as long as the child, then prints the token and the call's status.
# Between calls it waits outside the folder, which Windows will not delete while a process works in it; it ends itself
# once code.py is gone: the run deletes its workspace when it ends.
SERVER = """\
import os, sys, threading, time, traceback
import numpy   # before '.' is on the path: an import from the parent folder would leave '.' cached on it
numpy.trapz = getattr(numpy, 'trapz', numpy.trapezoid)   # numpy 2 removed the name the model's code writes; it failed once a run
numpy.set_printoptions(legacy='1.25')   # 2.793, not numpy 2's np.float64(2.793): 49,000 of 738,000 characters printed in six runs
sys.path[:0] = ['.', {source!r}]
commands, sys.stdin = sys.stdin, open(os.devnull)
home, folder = os.getcwd(), sys.argv[2]
def watch():
    while os.path.isfile(os.path.join(folder, 'code.py')):
        time.sleep(2)
    os._exit(0)
threading.Thread(target=watch, daemon=True).start()
space = {{'__name__': '__main__'}}
for _ in commands:
    status = 0
    try:
        os.chdir(folder)
        exec(compile(open('code.py', encoding='utf-8').read(), 'code.py', 'exec'), space)
    except SystemExit as stop:
        status = stop.code if isinstance(stop.code, int) else int(stop.code is not None)
    except BaseException:
        kind, value, where = sys.exc_info()
        traceback.print_exception(kind, value, where.tb_next)
        status = 1
    finally:
        os.chdir(home)
    sys.stderr.flush()
    print('\\n' + sys.argv[1], status, flush=True)
"""
_CHILDREN: dict = {}   # str(folder): the folder's child interpreter, {"process", "token", "said" (a queue of its output)}
_CHILDREN_LOCK = threading.Lock()


def _child(folder) -> dict:
    """The folder's child interpreter, started the first time and after it was stopped (``run_code``)."""
    import os
    import queue
    import secrets
    import subprocess
    import sys
    from pathlib import Path

    with _CHILDREN_LOCK:
        found = _CHILDREN.get(str(folder))
        if found and found["process"].poll() is None:
            return found
        source = str(Path(__file__).resolve().parents[1])   # the folder that holds this package
        environment = {key: value for key, value in os.environ.items() if key.upper() in CODE_ENVIRONMENT}
        environment["MPLBACKEND"] = "Agg"
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        token = secrets.token_hex(12)
        process = subprocess.Popen([sys.executable, "-I", "-u", "-X", "utf8", "-c", SERVER.format(source=source), token, str(folder)], cwd=Path(folder).parent,
                                   env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **options)
        said = queue.Queue()

        def read():   # None once the child's output ends
            for chunk in iter(lambda: process.stdout.read1(65536), b""):
                said.put(chunk)
            said.put(None)

        threading.Thread(target=read, daemon=True).start()
        found = _CHILDREN[str(folder)] = {"process": process, "token": token, "said": said, "source": source}
        return found


def stop_code(folder) -> None:
    """Stop the folder's child interpreter, if one runs: its variables go (the run ends, or a call failed past repair)."""
    with _CHILDREN_LOCK:
        found = _CHILDREN.pop(str(folder), None)
    if found:
        found["process"].kill()
        found["process"].wait()
        for pipe in (found["process"].stdin, found["process"].stdout):
            try:
                pipe.close()
            except OSError:   # already broken by the kill
                pass


@atexit.register
def _stop_all() -> None:
    for folder in list(_CHILDREN):
        stop_code(folder)


def _without_paths(said: str, folder, source: str) -> str:
    """What the child printed, with this computer's folders replaced by a word each: the workspace, the app's source,
    the Python that runs it and the user's home folder (an error names the interpreter's files, and an installed
    copy keeps those under the user's profile, whose name is the account's). Each is matched as written with either
    slash and with doubled backslashes (a path inside a printed string), whatever the case on Windows."""
    import os
    import sys
    from pathlib import Path

    places = [(str(folder), "."), (source, "<app>"), (sys.prefix, "<python>"), (sys.base_prefix, "<python>"),
              (str(Path(sys.executable).parent), "<python>"), (str(Path.home()), "<home>")]
    for place, word in sorted(places, key=lambda pair: -len(pair[0])):   # the longest first: a folder before its parents
        parts = [re.escape(part) for part in re.split(r"[\\/]+", place) if part]
        if len(parts) < 2:   # a bare drive or "/" is in every path
            continue
        lead = r"[\\/]+" if place.startswith(("/", "\\")) else ""
        said = re.sub(lead + r"[\\/]+".join(parts), lambda _: word, said, flags=re.IGNORECASE if os.name == "nt" else 0)
    return said


def run_code(folder, code) -> str:
    """Run the model's Python in ``folder`` and say what it printed. One child interpreter per folder runs every call,
    so variables, imports and loaded arrays stay from one call to the next.

    The child is the app's own interpreter started isolated (``-I``: no PYTHON* variables, user site or current
    folder on its path; ``-X utf8``), with the folder and the app's own package put on its path (``SERVER``). It is
    never given the experiment's path, and its environment keeps only ``CODE_ENVIRONMENT`` (no API key, token or proxy
    setting). A call is stopped at ``CODE_SECONDS`` or past ``MOST_CODE_OUTPUT`` printed, and then the child with it:
    the next call starts a fresh one, its variables gone (the error says so). A ``figure.png`` it saves is handed on as
    a picture (``take_picture``); one left by an earlier call is removed first. ``stop_code`` ends the child.

    What this does not prevent: the code runs as the chemist's user, so it can read and write any file that user
    can, including the experiment if it finds it on disk, and it can open network connections (Python offers no
    simple sandbox; leaving out proxy settings only stops traffic that needs a proxy). A process the code starts
    itself is not stopped with it on Windows. Stopping the Analysis does not stop a call already running; it ends
    within ``CODE_SECONDS``."""
    import queue
    import re
    import time
    from pathlib import Path

    if not isinstance(code, str) or not code.strip():
        raise ValueError("Give the Python source as code.")
    folder = Path(folder)
    (folder / "figure.png").unlink(missing_ok=True)
    (folder / "code.py").write_text(code, encoding="utf-8")
    child = _child(folder)
    started = time.monotonic()
    printed, status, failure = bytearray(), None, None
    end = re.compile(rb"\n" + child["token"].encode() + rb" (-?\d+)\r?\n")
    try:
        child["process"].stdin.write(b"run\n")
        child["process"].stdin.flush()
    except OSError:   # the child ended between calls: the reader says how
        pass
    while status is None and failure is None:
        try:
            chunk = child["said"].get(timeout=max(CODE_SECONDS - (time.monotonic() - started), .01))
        except queue.Empty:
            failure = "late"
            break
        if chunk is None:
            failure = "ended"
            break
        printed.extend(chunk)
        found = end.search(printed)
        if found:
            status = int(found.group(1))
            del printed[found.start():]
        elif len(printed) >= MOST_CODE_OUTPUT:
            failure = "flooded"
    if failure:   # the child is stopped and its variables go with it; the next call starts a fresh one
        stop_code(folder)
    seconds = time.monotonic() - started
    said = printed.decode("utf-8", errors="replace").replace("\r\n", "\n")
    said = _without_paths(said, folder, child["source"])   # no user folder in a traceback
    tail = said[-MOST_DETAILED:]   # where a traceback is
    lost = " Its variables are lost: the next call starts a fresh Python."
    if failure == "late":
        raise ValueError(f"the code was stopped at the limit of {CODE_SECONDS:g} s.{lost} Its last output:\n{tail}")
    if failure == "flooded":
        raise ValueError(f"the code printed more than {MOST_CODE_OUTPUT / 1e6:g} MB and was stopped: print less.{lost}")
    if failure == "ended":
        raise ValueError(f"the Python running the code ended (exit code {child['process'].returncode}) after {seconds:.1f} s.{lost}\n{tail}")
    if status:
        raise ValueError(f"the code ended with an error (exit code {status}) after {seconds:.1f} s:\n{tail}")
    png, words = _figure(folder / "figure.png")
    if png is not None:
        _PICTURE.png = png
    return "\n".join(part for part in (f"The code ran in {seconds:.1f} s and printed:" if said.strip() else
                                       f"The code ran in {seconds:.1f} s and printed nothing.", said.rstrip(), words) if part)


def open_fragments(store, data) -> str:
    from . import fragments

    sample = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    found = fragments.open_fragments(store, sample)
    if not found:
        return "The app read no fragment from the open signals (it needs an HSQC or coupled 1H multiplets no listed compound explains)."
    return "\n".join(["Fragments the app reads from the signals no listed compound explains (spin systems named as groups):"]
                     + [item["text"] + (f" About {item['per_standard']:.2f} per standard." if item.get("per_standard") else "") for item in found])


def _siblings(store) -> dict:
    """``{name: experiment folder}`` of the other reactions of the batch this experiment is one of (the batch's
    ``batch.json`` beside it); {} for an experiment outside a batch."""
    import json
    from pathlib import Path

    from .batch import STATE_FILE

    here = Path(str(store.path).removeprefix("\\\\?\\")).resolve()
    state = here.parent / STATE_FILE
    try:
        rows = json.loads(state.read_text(encoding="utf-8")).get("reactions", [])
    except (OSError, ValueError):
        return {}
    found = {}
    for row in rows:
        folder = Path(row.get("experiment") or "")
        folder = folder if folder.is_absolute() else here.parent / folder
        # a folder that holds no experiment is never opened: opening would make one
        if row.get("experiment") and folder.resolve() != here and (folder / "analysis.sqlite").is_file():
            found[str(row.get("name") or folder.stem)] = folder
    return found


def sibling(store, data, vial, tool, arguments) -> str:
    found = _siblings(store)
    if not found:
        raise ValueError("This experiment is not one of a batch: there is no sibling vial to read.")
    if vial not in found:
        raise ValueError(f"No sibling vial {vial}; the others of this screen are {', '.join(found)}.")
    if tool in ("sibling", "run_python") or tool not in RUN:
        raise ValueError(f"There is no tool {tool} to use on a sibling vial.")
    said, failed = answer(found[vial], tool, arguments, most=MOST_DETAILED)
    if failed:
        raise ValueError(said)
    return f"In {vial} (its own labels S1, T1, C1 ...):\n{said}"


# ---- what the analysts computed with scripts and the tools above could not ---------------------------------------
# Metals a catalyst brings, for the isotope tool alone (``ions.ISOTOPES`` serves the app's own checks of an ion, which
# these would change): a live run asked for an iridium complex's pattern twice and was told the element is not
# tabulated. As for boron there, 0 is each metal's most abundant isotope and the others stand below or above it.
METAL_ISOTOPES = {
    "D": {0: 1.}, "T": {0: 1.},
    "Ir": {-2: .373, 0: .627}, "Cu": {0: .6915, 2: .3085}, "Co": {0: 1.}, "Rh": {0: 1.}, "Au": {0: 1.}, "Mn": {0: 1.},
    "Al": {0: 1.}, "Li": {-1: .0759, 0: .9241}, "Mg": {0: .7899, 1: .1000, 2: .1101},
    "Ag": {0: .5184, 2: .4816}, "Cr": {-2: .0435, 0: .8379, 1: .0950, 2: .0236},
    "Ti": {-2: .0825, -1: .0744, 0: .7372, 1: .0541, 2: .0518},
    "Ni": {0: .6808, 2: .2622, 3: .0114, 4: .0363, 6: .0093}, "Fe": {-2: .0585, 0: .9175, 1: .0212, 2: .0028},
    "Zn": {0: .4917, 2: .2773, 3: .0404, 4: .1845, 6: .0061},
    "Zr": {0: .5145, 1: .1122, 2: .1715, 4: .1738, 6: .0280},
    "Mo": {-6: .1453, -4: .0915, -3: .1584, -2: .1667, -1: .0960, 0: .2439, 2: .0982},
    "Pd": {-4: .0102, -2: .1114, -1: .2233, 0: .2733, 2: .2646, 4: .1172},
    "Ru": {-6: .0554, -4: .0187, -3: .1276, -2: .1260, -1: .1706, 0: .3155, 2: .1862},
    "Sn": {-8: .0097, -6: .0066, -5: .0034, -4: .1454, -3: .0768, -2: .2422, -1: .0859, 0: .3258, 2: .0463, 4: .0579},
    "W": {-2: .2650, -1: .1431, 0: .3064, 2: .2843},
    "Pt": {-1: .3286, 0: .3378, 1: .2521, 3: .0736},
}
MOST_SPAN = 10            # how far below and above M an isotope pattern is followed


def _isotopes() -> dict:
    from .ions import ISOTOPES
    return {**ISOTOPES, **METAL_ISOTOPES}


def _formula_counts(formula: str) -> dict:
    import re

    ISOTOPES = _isotopes()
    found = re.findall(r"([A-Z][a-z]?)(\d*)", str(formula))
    if not found or "".join(element + count for element, count in found) != str(formula).strip():
        raise ValueError(f"{formula!r} is no formula such as C16H12Cl2NO (elements and counts only, no charge).")
    counts = {}
    for element, count in found:
        if element not in ISOTOPES:
            raise ValueError(f"No isotope abundances are tabulated for {element}; the elements are {', '.join(ISOTOPES)}.")
        counts[element] = counts.get(element, 0) + int(count or 1)
    return counts


def _pattern(counts: dict, low: int = 0, high: int = ISOTOPE_PEAKS - 1) -> list[float]:
    """Heights of M+``low`` to M+``high`` for a formula, in percent of M: the peak of every element's most abundant
    isotope where a metal or boron is in it, of its lightest otherwise."""
    ISOTOPES = _isotopes()
    total = {0: 1.}
    for element, count in counts.items():
        for _ in range(count):
            step = {}
            for offset, weight in total.items():
                for shift, share in ISOTOPES[element].items():
                    if -MOST_SPAN - 2 <= offset + shift <= MOST_SPAN + 2:
                        step[offset + shift] = step.get(offset + shift, 0.) + weight * share
            total = step
    return [100 * total.get(offset, 0.) / total[0] for offset in range(low, high + 1)]


def isotope_pattern(store, data, timepoint, retention_time_min, polarity, mz, formula, background=True) -> str:
    import numpy as np

    from .lcms import stretch_spectrum

    run = _run(data, timepoint)
    detectors = [item for item in _saved(store, run)["detectors"] if item["kind"] == "MS" and item.get("polarity") in (None, polarity)]
    if not detectors:
        return f"No {polarity} mode mass signal was kept for {run['timepoint']}."
    counts = _formula_counts(formula) if str(formula).strip() else None
    tables = _isotopes()
    # a metal's or boron's lighter isotopes stand below M: the pattern is followed as far down as the formula reaches
    low = max(sum(count * min(min(tables[element]), 0) for element, count in counts.items()), -MOST_SPAN) if counts else 0
    high = max(ISOTOPE_PEAKS - 1, min(max(max(tables[element]) for element in counts), MOST_SPAN)) if counts else ISOTOPE_PEAKS - 1
    steps = [step for step in range(low, high + 1) if step]
    expected = dict(zip(range(low, high + 1), _pattern(counts, low, high))) if counts else None
    start, end = _around(retention_time_min, APEX_HALF_MIN)
    lines = []
    for detector in detectors:
        spectrum, averaged, beside = stretch_spectrum(detector["time_min"], detector["data"], start, end, background=bool(background))
        labels = np.asarray(detector["labels"], dtype=float)
        heights = {step: float(spectrum[np.abs(labels - (float(mz) + step)) <= run["tolerance_da"]].max(initial=0.)) for step in [0] + steps}
        if heights[0] <= 0:
            lines.append(f"No ion at m/z {float(mz):.1f}{polarity} stands above the background between {start:.3f} and {end:.3f} min of {run['timepoint']}.")
            continue
        measured = {step: 100 * heights[step] / heights[0] for step in steps}
        lines.append(f"m/z {float(mz):.1f}{polarity} of {run['timepoint']}, {start:.3f} to {end:.3f} min (the mean of {averaged} spectra"
                     + (f" less the mean of {beside} beside them" if beside else ", no background taken") + "), heights with M = 100: "
                     + ", ".join(f"M{step:+d} {measured[step]:.1f}" for step in steps))
        lines.append(f"An M+1 of {measured[1]:.1f} is about {measured[1] / 1.08:.0f} carbons at 1.08 each (a nitrogen adds 0.37); "
                     f"the height of M is {heights[0]:.3g}: a saturated ion reads its M+1 and M+2 too high.")
        if expected:
            worst = max(steps, key=lambda step: abs(measured[step] - expected[step]))
            lines.append(f"Expected for {formula}: " + ", ".join(f"M{step:+d} {expected[step]:.1f}" for step in steps)
                         + f". Largest difference: M{worst:+d}, measured {measured[worst]:.1f} against {expected[worst]:.1f}."
                         + (" With a metal or boron in the formula, M is the peak of its most abundant isotope: give that peak's m/z."
                            if low < 0 else ""))
    return "\n".join(lines)


def mass_differences(store, data, timepoint) -> str:
    from . import candidate_pool, consult

    run = _run(data, timepoint)
    parts = next((item["components"] for item in consult._components(store, data) if item["timepoint"] == run["timepoint"]), [])
    real = sorted((part for part in parts if part.get("neutral_mass") is not None and not part.get("background") and not part.get("contaminant")),
                  key=lambda part: part["neutral_mass"])
    if len(real) < 2:
        return f"{run['timepoint']} has fewer than two components with a neutral mass."
    from .result_text import WORDS
    flask = candidate_pool.flask(store, [item["smiles"] for item in data["listed"] if item["word"] == WORDS["found"]])   # no names: this is sent
    named = list(COMMON_DIFFERENCES)
    for name, _, mass, *_ in candidate_pool._units(flask):
        named += [(f"one {name}", mass), (f"one {name} less 2 H (joined on)", mass - 2.0157)]
    tolerance, lines, unnamed = run["tolerance_da"], [], {}
    for first, light in enumerate(real):
        for heavy in real[first + 1:]:
            gap = heavy["neutral_mass"] - light["neutral_mass"]
            if gap <= tolerance:
                continue
            pair = (f"{heavy['neutral_mass']:.1f} ({heavy['retention_time_min']:.2f} min) - {light['neutral_mass']:.1f} "
                    f"({light['retention_time_min']:.2f} min) = {gap:.1f}")
            names = [name for name, mass in named if abs(gap - mass) <= tolerance]
            if names:
                lines.append(pair + ": " + " or ".join(names))
            else:
                unnamed.setdefault(round(gap), []).append(pair)
    recurring = [f"about {gap}: " + "; ".join(pairs) for gap, pairs in sorted(unnamed.items()) if len(pairs) > 1]
    said = [f"Differences between the neutral masses of the {len(real)} components of {run['timepoint']} (within {tolerance:g}) that equal a common "
            f"change or a compound of the flask: {len(lines)}" + (f", the first {MOST_DIFFERENCES} given" if len(lines) > MOST_DIFFERENCES else "")
            + ". Leads, not evidence: at unit resolution a difference fits several things."] + lines[:MOST_DIFFERENCES]
    if recurring:
        said += ["Differences with no such name that recur (a family of products):"] + recurring[:MOST_DIFFERENCES // 3]
    return "\n".join(said)


def find_coupling(store, data, spectrum, hz, tolerance_hz) -> str:
    from . import consult
    from .processed_spectra import effective_experiment

    found = _spectrum(data, spectrum)
    mhz = found.get("frequency_mhz")
    if len(found["isotopes"]) != 1 or not mhz:
        raise ValueError(f"{spectrum} is no 1D spectrum with a known field.")
    want, slack = abs(float(hz)), abs(float(tolerance_hz))
    lines = []
    if found["isotopes"] == ["1H"]:
        experiment = effective_experiment(store, store.get("experiment", found["experiment_id"]))
        shared = [item for item in consult._multiplets(store, experiment)
                  if any(abs(value - want) <= slack for value in item.get("couplings_hz") or [])]
        lines.append(f"Multiplets of {spectrum} with a coupling of {want:.1f} Hz (within {slack:.1f}), by the app's line fitting: {len(shared)}")
        lines += [f"{item['ppm']:.3f} ({item['category']}{consult._couplings(item.get('couplings_hz'))}; "
                  f"{item['range_ppm'][1]:.3f} to {item['range_ppm'][0]:.3f})" for item in sorted(shared, key=lambda item: -item["ppm"])]
    places = sorted((peak["ppm"] for peak in found["peaks"]), reverse=True)
    pairs = [(high, low) for first, high in enumerate(places) for low in places[first + 1:] if abs((high - low) * mhz - want) <= slack]
    lines.append(f"Pairs of picked lines of {spectrum} {want:.1f} Hz apart (within {slack:.1f}): {len(pairs)}"
                 + (f", the first {MOST_PAIRS} given" if len(pairs) > MOST_PAIRS else "")
                 + "; two lines this far apart are one doublet or two lines of one multiplet, or stand so by chance")
    lines += [f"{high:.4f} / {low:.4f} ({(high - low) * mhz:.2f} Hz)" for high, low in pairs[:MOST_PAIRS]]
    return "\n".join(lines)


def _each_vial(store, read) -> list[str]:
    """One line per vial of the screen, this one first: ``read(a vial's store)``, or why it could not be read."""
    from .store import Store

    others = _siblings(store)
    if not others:
        raise ValueError("This experiment is not one of a batch: there is no sibling vial to compare with.")
    lines = [f"this vial: {read(store)}"]
    for name, folder in others.items():
        try:
            with Store(folder) as other:
                lines.append(f"{name}: {read(other)}")
        except Exception as error:   # one vial that cannot be read leaves the others
            lines.append(f"{name}: could not be read ({error})")
    return lines


def ion_across_vials(store, data, mz, polarity) -> str:
    from .batch import _saved_run
    from .lcms import ion_trace
    from .providers import load_settings

    def read(vial):
        run = _saved_run(vial)
        if run is None:
            return "no LC-MS run"
        tolerance = float(load_settings(vial).get("mz_tolerance_da", .3))
        said = []
        for detector in run["detectors"]:
            if detector["kind"] == "MS" and detector.get("polarity") in (None, polarity):
                said += [f"{when:.2f} min (S/N {snr:.0f}, area {area:.3g})" for when, snr, area in _trace_peaks(*ion_trace(detector, float(mz), tolerance))]
        return ", ".join(said) or f"no peak above S/N {TRACE_SNR:g}"

    return "\n".join([f"m/z {float(mz):.1f}{polarity} in the LC-MS run of the reaction timepoint of every vial of the screen: its peaks. Areas "
                      "compare one ion between vials run by one method; they measure no amount."] + _each_vial(store, read))


def signal_across_vials(store, data, low_ppm, high_ppm, reference_low_ppm, reference_high_ppm) -> str:
    import numpy as np

    from . import amounts
    from .processed_spectra import effective_experiment
    from .spectral_screen import noise_sd

    (low, high), (ref_low, ref_high) = sorted((float(low_ppm), float(high_ppm))), sorted((float(reference_low_ppm), float(reference_high_ppm)))

    def spectrum(vial):
        """(shift, flattened values, noise) of the reaction timepoint's 1H spectrum, or None."""
        sample = (vial.list("analysis") or [{}])[-1].get("sample_id")
        experiment = next((item for item in vial.list("experiment") if item.get("role") == "target" and item.get("isotopes") == ["1H"]
                           and item.get("sample_id", sample) == sample), None)
        if experiment is None:
            return None
        # as compared, like every other tool reads it: the stored axis stood 0.056 ppm from that in the first live run,
        # and the windows the model gave fell beside their lines
        experiment = effective_experiment(vial, experiment)
        values = np.real(np.asarray(vial.read_array(experiment["data_hash"])))
        x, flat, _ = amounts.baseline(vial.read_array(experiment["axes"][0]["values_hash"]), values)
        order = np.argsort(x)   # ascending, so that an integral has the sign of its signal
        return np.asarray(x, dtype=float)[order], np.asarray(flat, dtype=float)[order], float(noise_sd(values)) or 1.

    def top(found, near=None):
        """(shift, height over the noise) of the reference line: in this vial the tallest point of the window; in a
        sibling (``near``: this vial's line and its height) the maximum nearest that shift within ``ALIGN_PPM`` that
        is a line of that size. The tallest there was a neighbor's in the first live run: a doublet of the substrate
        0.05 ppm from the standard's singlet, in the vials that hold more of the substrate."""
        x, flat, noise = found
        slack = ALIGN_PPM if near else 0.
        inside = np.flatnonzero((x >= ref_low - slack) & (x <= ref_high + slack))
        if not len(inside):
            return None, 0.
        if near:
            floor = max(ALIGN_SNR, ALIGN_SHARE * near[1]) * noise
            tops = [index for index in inside[1:-1] if flat[index] >= floor and flat[index] > flat[index - 1] and flat[index] >= flat[index + 1]]
            if not tops:
                return None, 0.
            index = min(tops, key=lambda index: abs(x[index] - near[0]))
        else:
            index = inside[int(flat[inside].argmax())]
        return float(x[index]), float(flat[index] / noise)

    own = spectrum(store)
    if own is None:
        raise ValueError("This vial has no 1H spectrum of the reaction timepoint.")
    home, height = top(own)
    if home is None or height < ALIGN_SNR:
        raise ValueError(f"No line stands {ALIGN_SNR:g} times above the noise between {ref_high:.3f} and {ref_low:.3f} ppm of this vial to align on.")
    here = (home, height)

    def read(vial):
        found = spectrum(vial)
        if found is None:
            return "no 1H spectrum of the reaction timepoint"
        there, height = top(found, None if vial is store else here)   # this vial's own line is the one in the window given
        if there is None or height < ALIGN_SNR:
            return f"no reference line within {ALIGN_PPM:g} ppm of the window (the compound is not in this vial, or far smaller)"
        moved = there - home
        x, flat, _ = found
        reference = amounts.local_integral(x, flat, ref_low + moved, ref_high + moved)
        if reference <= 0:
            return "the reference window integrates to nothing"
        return (f"{amounts.local_integral(x, flat, low + moved, high + moved) / reference:.4f} of the reference window "
                f"(its line at {there:.4f} ppm, {moved:+.4f} from this vial's; {height:.0f} times the noise)")

    return "\n".join([f"The 1H integral of {high:.3f} to {low:.3f} ppm over that of the reference window {ref_high:.3f} to {ref_low:.3f} ppm, in the "
                      "reaction timepoint of every vial of the screen. Each sibling vial is aligned on the line nearest this vial's reference "
                      f"line (within {ALIGN_PPM:g} ppm, and at least {ALIGN_SHARE:.0%} as tall over its noise): check the shift given for each. "
                      "Both windows have a straight baseline through the stretches just outside them. A signal that moves with the "
                      "medium differently from the reference line may leave a narrow window."] + _each_vial(store, read))


RUN = {"extract_ion_trace": extract_ion_trace, "zoom_1h": zoom_1h, "map_partners": map_partners,
       "predict_shifts": predict_shifts, "assign": assign, "component_spectrum": component_spectrum,
       "inventory": inventory, "read_trace": read_trace, "difference": difference, "integrate": integrate, "fit_lines": fit_lines,
       "list_peaks": list_peaks, "read_map": read_map, "subtracted": subtracted, "list_components": list_components,
       "mass_spectrum": mass_spectrum, "uv_spectrum": uv_spectrum, "uv_trace": uv_trace, "amounts": amounts,
       "explain_mass": explain_mass, "open_fragments": open_fragments, "sibling": sibling,
       "isotope_pattern": isotope_pattern, "mass_differences": mass_differences, "find_coupling": find_coupling, "amount": amount,
       "ion_across_vials": ion_across_vials, "signal_across_vials": signal_across_vials,
       "fit_multiplet": fit_multiplet, "hydrogens_in_window": hydrogens_in_window, "upper_bound": upper_bound,
       "lookup_signals": lookup_signals, "view": view, "pick_window": pick_window, "check_candidate": check_candidate,
       "amount_bounds": amount_bounds, "cross_peak_at": cross_peak_at, "partners_of": partners_of, "unit_ledger": unit_ledger,
       "map_table": map_table, "stack_1h": stack_1h, "run_python": run_python}

_SPECTRUM = {"type": "string", "description": "A spectrum's label, such as S1."}
_TIMEPOINT = {"type": "string", "description": "The timepoint label, such as T1."}
_PPM = {"type": "number"}
_OLD = {tool["name"]: tool for tool in TOOLS}


def _loose(tool: dict) -> dict:
    return {key: value for key, value in tool.items() if key != "strict"}


# None of these is "strict" (input guaranteed to fit the schema): the API compiles every strict tool of a request into
# one grammar and refused this many (first "Too many strict tools (23)", the limit being 20, then with 20 "The
# compiled grammar is too large"). The guarantee is kept for the record tools, which write the report; a data tool
# checks its own input and says what is wrong with a call (``answer``).
DETAILED_TOOLS = [
    {"name": "amount_bounds", "eager_input_streaming": True,
     "description": "Every listed compound's amount on one 1H spectrum two ways: the app's 1H fit (the best single explanation, "
                    "and the range of near-best ones) and the range of amounts the peaks allow when compounds share peaks and each "
                    "predicted shift may miss by its usual error. Use it where signals overlap, before stating an amount or that a "
                    "compound is absent. unit: a listed compound's label, for amounts per mol of it.",
     "input_schema": _schema({"spectrum": _SPECTRUM, "unit": {"type": "string", "description": "Leave out for shares of the listed compounds."}},
                             ["spectrum"])},
    {"name": "inventory", "eager_input_streaming": True,
     "description": "Every spectrum and LC-MS run of the experiment in detail: nucleus, field, solvent, timepoint, range and digital "
                    "resolution, signal-to-noise, processing and referencing, how little of a compound it could show, and the sibling "
                    "vials of a screen. Part 1 of the sheet holds the quality of each in short.",
     "input_schema": _schema({}, [])},
    {"name": "read_trace", "eager_input_streaming": True,
     "description": "A stretch of a 1D spectrum (1H, 13C, 19F) point by point, in units of its noise: line shapes, shoulders, "
                    "satellites, baseline. Under about 0.3 ppm of a 1H spectrum every point is given; a wider stretch gives the largest "
                    "point of each step. residual true reads what is left after the app subtracted the medium's lines (1H and 13C).",
     "input_schema": _schema({"spectrum": _SPECTRUM, "low_ppm": _PPM, "high_ppm": _PPM, "residual": {"type": "boolean"}},
                             ["spectrum", "low_ppm", "high_ppm", "residual"])},
    {"name": "integrate", "eager_input_streaming": True,
     "description": "Integrals of windows of a 1D spectrum as ratios to the first window, with what the noise alone gives, and in "
                    "hydrogens where the app measured amounts. baseline \"local\" takes a straight line through the stretches just "
                    "outside each window (a signal on another's foot); \"flat\" one line through the spectrum's quietest stretches; "
                    "\"ends\" a line through each window's own two ends (a broad line on another's slope). residual true integrates "
                    "what is left after the app subtracted the medium's lines (a signal beside or under a solvent line).",
     "input_schema": _schema({"spectrum": _SPECTRUM,
                              "windows": {"type": "array", "items": _schema({"low_ppm": _PPM, "high_ppm": _PPM}, ["low_ppm", "high_ppm"])},
                              "baseline": {"type": "string", "enum": ["local", "flat", "ends"]},
                              "residual": {"type": "boolean", "description": "Leave out for the spectrum as measured."}},
                             ["spectrum", "windows", "baseline"])},
    {"name": "amount", "eager_input_streaming": True,
     "description": "Amounts in mol per mol of the internal standard from 1H integrals, with the division by hydrogen counts done "
                    "here: give the standard's window with the hydrogens it holds, and each window of ONE compound with the "
                    "hydrogens it holds of that compound. Returns each window's amount, and their range and median. Baselines and "
                    "residual as in integrate. Use it for every amount: never divide by hydrogens by hand.",
     "input_schema": _schema({"spectrum": _SPECTRUM,
                              "standard": _schema({"low_ppm": _PPM, "high_ppm": _PPM, "hydrogens": {"type": "number"}}, ["low_ppm", "high_ppm", "hydrogens"]),
                              "windows": {"type": "array", "items": _schema({"low_ppm": _PPM, "high_ppm": _PPM, "hydrogens": {"type": "number"}},
                                                                            ["low_ppm", "high_ppm", "hydrogens"])},
                              "baseline": {"type": "string", "enum": ["local", "flat", "ends"]},
                              "residual": {"type": "boolean", "description": "Leave out for the spectrum as measured."}},
                             ["spectrum", "standard", "windows", "baseline"])},
    {"name": "fit_lines", "eager_input_streaming": True,
     "description": "Lorentzian lines fitted to a window of a 1D spectrum: each line's position (ppm and Hz), width, share of the "
                    "area, height over the spectrum's noise and area in units of that noise times Hz (the same unit in every window "
                    "and in integrate, so lines of different windows can be compared), and the spacings between neighbors in Hz. "
                    "Its areas are not amounts unless the lines are sharp and resolved: real lines are not exactly Lorentzian, and "
                    "overlapped lines trade area in the fit. Measure amounts with integrate or amount.",
     "input_schema": _schema({"spectrum": _SPECTRUM, "low_ppm": _PPM, "high_ppm": _PPM,
                              "snr": {"type": "number", "description": "Fit again with lines from this many times the noise (5 when left out): "
                                                                          "lower for a shoulder the fit left out, higher for fewer lines."}},
                             ["spectrum", "low_ppm", "high_ppm"])},
    {"name": "list_peaks", "eager_input_streaming": True,
     "description": "The app's picked peaks of any spectrum or map between two shifts (of the first axis), with the listed compounds "
                    "they are assigned to; for 1H also the multiplets with their couplings. The app's picking, to be checked.",
     "input_schema": _schema({"spectrum": _SPECTRUM, "low_ppm": _PPM, "high_ppm": _PPM}, ["spectrum", "low_ppm", "high_ppm"])},
    {"name": "read_map", "eager_input_streaming": True,
     "description": "The maxima of a box of a 2D map (HSQC, HMBC, COSY, 1H-15N HSQC or HMBC), read from the map itself: position, signal-to-noise, sign "
                    "in an edited map, and whether a far stronger peak shares its row or column (a ridge). f2 is the first axis (1H), f1 the second.",
     "input_schema": _schema({"spectrum": _SPECTRUM, "f2_low_ppm": _PPM, "f2_high_ppm": _PPM, "f1_low_ppm": _PPM, "f1_high_ppm": _PPM},
                             ["spectrum", "f2_low_ppm", "f2_high_ppm", "f1_low_ppm", "f1_high_ppm"])},
    _loose(_OLD["map_partners"]),
    {"name": "subtracted", "eager_input_streaming": True,
     "description": "What the app did to a spectrum before picking its peaks: the reference offset and its anchor, each line of the "
                    "medium it fitted and subtracted with its 13C satellites, and the regions the medium hides.",
     "input_schema": _schema({"spectrum": _SPECTRUM}, ["spectrum"])},
    {"name": "difference", "eager_input_streaming": True,
     "description": "A stretch of one 1D spectrum minus scale times another of the same nucleus (another timepoint, a starting "
                    "material's tube), point by point in units of the noise: what appeared or went. Take the scale from the ratio of "
                    "a line both hold (a solvent or the standard) and shift_ppm from where that line sits in each.",
     "input_schema": _schema({"spectrum": _SPECTRUM, "minus": _SPECTRUM, "scale": {"type": "number"},
                              "shift_ppm": {"type": "number", "description": "Added to the second spectrum's shifts; 0 when they agree."},
                              "low_ppm": _PPM, "high_ppm": _PPM}, ["spectrum", "minus", "scale", "shift_ppm", "low_ppm", "high_ppm"])},
    _loose(_OLD["predict_shifts"]),
    {"name": "assign", "eager_input_streaming": True,
     "description": "A structure laid against the analyzed timepoint's peaks, position by position: for each carbon its predicted "
                    "13C and 1H shifts and the measured candidates (HSQC cross-peaks, 13C lines), each with the HMBC and COSY peaks "
                    "that fit the structure's bonds. Call it for every compound you hold or are testing: the full assignment of a "
                    "compound, and the connectivity that makes it certain, in one call. In its answer \"HMBC n/m\": n of the m carbons "
                    "two or three bonds from the position's hydrogens show a cross-peak from them (\"HMBC from n/m\": n of the m "
                    "hydrogen-bearing positions two or three bonds away show one to it), each value listed under the position predicted "
                    "nearest (\"C2 131.9 130.6, C4 127.1\"), COSY likewise; \"no COSY\": none to the next carbon's hydrogens; \"HMBC "
                    "only\": no 13C line there. Pass multiple semicolon-separated SMILES ('SMILES1; SMILES2; ...') to batch them in one call.",
     "input_schema": _schema({"smiles": {"type": "string"}}, ["smiles"])},
    {"name": "list_components", "eager_input_streaming": True,
     "description": "Every component of one LC-MS run, one per compound it shows: retention time, UV share and maximum, neutral mass "
                    "with the ions that agree on it, isotope pattern, fragments as neutral losses, and what is background.",
     "input_schema": _schema({"timepoint": _TIMEPOINT}, ["timepoint"])},
    _loose(_OLD["component_spectrum"]), _loose(_OLD["extract_ion_trace"]),
    {"name": "mass_spectrum", "eager_input_streaming": True,
     "description": "The mass spectrum at a retention time in one polarity, less the background beside it: the tallest ions with "
                    "their heights, so isotope patterns, adduct families and fragments can be read from the data. background "
                    "false takes no background off: where another compound elutes within a few seconds, the subtraction distorts "
                    "or removes its ions and the isotope lines of this one.",
     "input_schema": _schema({"timepoint": _TIMEPOINT, "retention_time_min": {"type": "number"}, "polarity": {"type": "string", "enum": ["+", "-"]},
                              "half_width_min": {"type": "number", "description": "Spectra this far either side are averaged; 0.03 suits a sharp peak."},
                              "background": {"type": "boolean", "description": "Leave out to subtract the spectra beside the stretch."}},
                             ["timepoint", "retention_time_min", "polarity", "half_width_min"])},
    {"name": "uv_spectrum", "eager_input_streaming": True,
     "description": "The UV spectrum at a retention time from the diode array, less the background beside it: its maxima and its "
                    "shape (the chromophore class).",
     "input_schema": _schema({"timepoint": _TIMEPOINT, "retention_time_min": {"type": "number"}, "half_width_min": {"type": "number"}},
                             ["timepoint", "retention_time_min", "half_width_min"])},
    {"name": "uv_trace", "eager_input_streaming": True,
     "description": "The UV chromatogram at one wavelength, read from the diode array: its peaks with retention time, area and area "
                    "share. With calibrant_min and calibrant_amount (a peak the NMR counted, and its amount) each peak's amount is "
                    "given as well, as if it absorbed like the calibrant at this wavelength.",
     "input_schema": _schema({"timepoint": _TIMEPOINT, "wavelength_nm": {"type": "number"},
                              "calibrant_min": {"type": "number", "description": "Retention time of the peak to calibrate on; leave out for areas alone."},
                              "calibrant_amount": {"type": "number", "description": "That compound's amount by NMR, in the unit you report in."}},
                             ["timepoint", "wavelength_nm"])},
    {"name": "isotope_pattern", "eager_input_streaming": True,
     "description": "The heights of M+1 to M+4 of one ion at a retention time, measured at the apex less the background, the number "
                    "of carbons its M+1 stands for, and, with the formula of the ion (as it flies: with its H, Na or Cl), what that "
                    "formula gives: chlorine, bromine, boron, sulfur, the metals Ir, Ru, Pd, Cu, Ni, Co and Fe, and the carbon "
                    "count. For a metal complex give the m/z of the tallest peak (the metal's most abundant isotope); the lighter "
                    "isotopes are then read below it. formula \"\" for the measured heights alone.",
     "input_schema": _schema({"timepoint": _TIMEPOINT, "retention_time_min": {"type": "number"}, "polarity": {"type": "string", "enum": ["+", "-"]},
                              "mz": {"type": "number"}, "formula": {"type": "string"},
                              "background": {"type": "boolean", "description": "false: no background taken off (co-eluting compounds)."}},
                             ["timepoint", "retention_time_min", "polarity", "mz", "formula"])},
    {"name": "mass_differences", "eager_input_streaming": True,
     "description": "The differences between the neutral masses of one run's components that equal a common change (2 H, CH2, O, "
                    "H2O, an adduct misread, CO2 ...) or a compound of the flask (joined on, with or without loss of 2 H), and the "
                    "unnamed differences that recur: which components are one family.",
     "input_schema": _schema({"timepoint": _TIMEPOINT}, ["timepoint"])},
    {"name": "find_coupling", "eager_input_streaming": True,
     "description": "Where else in a 1D spectrum a coupling constant appears: the multiplets that show it and the pairs of picked "
                    "lines that far apart. Two multiplets that share a coupling are partners (the two CH of a CH=CH, an ethyl group).",
     "input_schema": _schema({"spectrum": _SPECTRUM, "hz": {"type": "number"}, "tolerance_hz": {"type": "number", "description": "0.3 suits a sharp spectrum."}},
                             ["spectrum", "hz", "tolerance_hz"])},
    {"name": "fit_multiplet", "eager_input_streaming": True,
     "description": "Fit one multiplet, or two that overlap, as first-order multiplets with each number of couplings from fewest to most "
                    "(at most 5), in one call of about 20 s: centre, couplings, area and what the fit leaves (rms) for each number. The "
                    "number of vicinal neighbours of a hydrogen is read from where the rms stops falling: it tells a CH with four "
                    "neighbours from one with three, where isomers share every shift. Give the multiplet with a little baseline either side.",
     "input_schema": _schema({"spectrum": _SPECTRUM, "low_ppm": _PPM, "high_ppm": _PPM, "multiplets": {"type": "integer", "enum": [1, 2]},
                              "fewest_couplings": {"type": "integer"}, "most_couplings": {"type": "integer"}},
                             ["spectrum", "low_ppm", "high_ppm", "multiplets", "fewest_couplings", "most_couplings"])},
    {"name": "hydrogens_in_window", "eager_input_streaming": True,
     "description": "The hydrogens measured in one window of a 1H spectrum (local baseline, in the unit of the app's amounts) against the "
                    "hydrogens the listed compounds predict there at their measured amounts, and the difference: whether a region is "
                    "accounted for, holds more than the listed compounds give, or less. For a balance by region.",
     "input_schema": _schema({"spectrum": _SPECTRUM, "low_ppm": _PPM, "high_ppm": _PPM}, ["spectrum", "low_ppm", "high_ppm"])},
    {"name": "upper_bound", "eager_input_streaming": True,
     "description": "How much of a compound a window of a 1H spectrum could hide: its tallest point as signal-to-noise and as an upper "
                    "bound per hydrogen in the unit of the app's amounts. For 'looked for and ruled out': say the bound, not only "
                    "that nothing was seen.",
     "input_schema": _schema({"spectrum": _SPECTRUM, "low_ppm": _PPM, "high_ppm": _PPM}, ["spectrum", "low_ppm", "high_ppm"])},
    {"name": "cross_peak_at", "eager_input_streaming": True,
     "description": "Is there an HSQC cross-peak at an expected place? Give the 1H shift (of the line you see) and the 13C shift "
                    "(predicted or from the 13C spectrum). Returns the cross-peaks there with their height over the noise and over "
                    "its surroundings (a solvent's row and the foot of a taller peak taken off), and how often a box of that size holds one by chance. "
                    "For a compound's methyl or CH under a solvent's 1H lines, and before calling a cross-peak a ridge.",
     "input_schema": _schema({"h_ppm": _PPM, "c_ppm": _PPM, "spectrum": _SPECTRUM,
                              "h_within": {"type": "number", "description": "Leave out for 0.05 ppm."},
                              "c_within": {"type": "number", "description": "Leave out for 3 ppm."}}, ["h_ppm", "c_ppm"])},
    {"name": "partners_of", "eager_input_streaming": True,
     "description": "What one bond cleavage of a compound would make: for a listed compound (C3) or any SMILES, the two pieces of "
                    "each bond outside a ring, capped with hydrogen, each checked by the app against the unclaimed 1H signals and "
                    "the HSQC. The two pieces of one cleavage form in equal amounts. For the by-products of a product you have "
                    "established (dealkylation, C-N or C-O cleavage). A piece is a proposal to test, never a result.",
     "input_schema": _schema({"compound": {"type": "string", "description": "A listed compound's label (C3) or one SMILES."}}, ["compound"])},
    {"name": "unit_ledger", "eager_input_streaming": True,
     "description": "The balance of your own amounts: give the compounds you hold present (labels or SMILES) with their amounts in "
                    "one unit. Returns, for each starting material of the scheme, how much of its group those compounds hold (one "
                    "that holds two counts twice), and what the compounds made from them lost or gained against the starting "
                    "materials: the atoms a step releases, summed. For 'does it add up to what was charged' and 'where did the "
                    "leaving group go'.",
     "input_schema": _schema({"amounts": {"type": "array", "items": _schema({"compound": {"type": "string"}, "amount": {"type": "number"}},
                                                                             ["compound", "amount"])}}, ["amounts"])},
    {"name": "check_candidate", "eager_input_streaming": True,
     "description": "Check ONE candidate against everything in one call, in place of five to eight separate requests: a listed "
                    "compound by its label (C3) or any structure by SMILES. Returns one compact table: the app's word and amount, "
                    "its evidence (each predicted signal seen or not seen, with the spectrum's limit, the upper bound, its 2D "
                    "partners), its predicted shifts, each predicted 1H shift beside the nearest measured signal with who has that "
                    "signal now, and the LC-MS components that have its mass.",
     "input_schema": _schema({"compound": {"type": "string", "description": "A listed compound's label such as C3, or one complete SMILES."}}, ["compound"])},
    {"name": "view", "eager_input_streaming": True,
     "description": "LOOK at a window of a spectrum: a picture comes back. A 1D window shows the trace with its axis, the app's picked "
                    "peaks as ticks (with the listed compound each is given to) and its multiplets as brackets with their hydrogens; "
                    "give scale (for example 20) to see small signals beside tall ones. A window of a 2D map (give f1_low_ppm and "
                    "f1_high_ppm too) shows contours and the picked cross-peaks. Use it as a chemist looks at a spectrum: for a "
                    "pattern's shape, a shoulder, what a pick or a bracket missed or merged.",
     "input_schema": _schema({"spectrum": _SPECTRUM, "low_ppm": _PPM, "high_ppm": _PPM,
                              "f1_low_ppm": {"type": "number", "description": "For a map only: the window on its second axis."},
                              "f1_high_ppm": {"type": "number", "description": "For a map only."},
                              "scale": {"type": "number", "description": "1D only: times the tallest line would overfill the picture. Leave out for 1."}},
                             ["spectrum", "low_ppm", "high_ppm"])},
    {"name": "pick_window", "eager_input_streaming": True,
     "description": "Pick the peaks of a window of a 1D spectrum again at a threshold you choose (snr, times the noise, 3 at least): "
                    "every maximum there with its height and the spacings in Hz. For lines the app's own picking left out or merged.",
     "input_schema": _schema({"spectrum": _SPECTRUM, "low_ppm": _PPM, "high_ppm": _PPM, "snr": {"type": "number"}},
                             ["spectrum", "low_ppm", "high_ppm", "snr"])},
    {"name": "lookup_signals", "eager_input_streaming": True,
     "description": "Look up a set of 1H signals taken as ONE compound (shifts, multiplicities, and hydrogens where known) in the "
                    "table of measured residue lines for this NMR solvent and in an index of predicted shifts of 91,000 compounds: "
                    "the hits with what agrees. A residue-table hit rests on measured lines; a shift-index hit on predicted shifts "
                    "alone, and is weaker; either is a proposal to test. For a lone line give snr, its height over the noise: it is "
                    "looked up only from 200.",
     "input_schema": _schema({"signals": {"type": "array", "items": _schema({"ppm": _PPM, "multiplicity": {"type": "string", "description": "s, d, t, q, dd, m, br ..."},
                                                                             "hydrogens": {"type": "number", "description": "Leave out where unknown."}},
                                                                            ["ppm", "multiplicity"])},
                              "snr": {"type": "number", "description": "For a lone line only."}}, ["signals"])},
    {"name": "ion_across_vials", "eager_input_streaming": True,
     "description": "One m/z in the reaction timepoint's LC-MS run of every vial of the screen in one call: its peaks with retention "
                    "time, signal-to-noise and area. Which vials make a compound (controls, duplicates, single-substrate vials).",
     "input_schema": _schema({"mz": {"type": "number"}, "polarity": {"type": "string", "enum": ["+", "-"]}}, ["mz", "polarity"])},
    {"name": "signal_across_vials", "eager_input_streaming": True,
     "description": "The 1H integral of one window in the reaction timepoint of every vial of the screen in one call, as a ratio to "
                    "a reference window you choose (a line of the internal standard, alone in its window in this vial): each vial "
                    "is aligned on that line, so a medium that moves every shift does not matter. Shifts as the other tools give them for this vial.",
     "input_schema": _schema({"low_ppm": _PPM, "high_ppm": _PPM, "reference_low_ppm": _PPM, "reference_high_ppm": _PPM},
                             ["low_ppm", "high_ppm", "reference_low_ppm", "reference_high_ppm"])},
    {"name": "amounts", "eager_input_streaming": True,
     "description": "The app's own amounts: each listed compound's ratio in each tube with its unit, the UV amounts calibrated on them, "
                    "flags where signals disagree, and the balance per group against the starting tube or the loading.",
     "input_schema": _schema({}, [])},
    {"name": "explain_mass", "eager_input_streaming": True,
     "description": "The app's proposers for a neutral mass no listed compound explains: the mass as sums of the flask's units, and "
                    "the structures those units reach by elementary steps. Leads, not evidence.",
     "input_schema": _schema({"neutral_mass": {"type": "number"}}, ["neutral_mass"])},
    {"name": "map_table", "eager_input_streaming": True,
     "description": "The whole C-H table of the reaction timepoint: part 3b of the sheet with every row in full (the sheet lists "
                    "rows of compounds the app decided by row alone, and counts long COSY partner lists).",
     "input_schema": _schema({}, [])},
    {"name": "stack_1h", "eager_input_streaming": True,
     "description": "One window of every 1H spectrum of the experiment (every timepoint, the chemist's reference tubes), stacked in "
                    "one picture with each spectrum's picked peaks; with a reference window, the window's integral as a ratio to it "
                    "in each spectrum, so amounts compare across tubes. Use it to tell what a starting material or reagent tube "
                    "brings and what changed between tubes.",
     "input_schema": _schema({"low_ppm": _PPM, "high_ppm": _PPM, "reference_low_ppm": _PPM, "reference_high_ppm": _PPM},
                             ["low_ppm", "high_ppm"])},
    {"name": "open_fragments", "eager_input_streaming": True,
     "description": "The fragments the app reads from the signals no listed compound explains: spin systems named as groups, with "
                    "the signals each rests on and its open valences.",
     "input_schema": _schema({}, [])},
    {"name": "sibling", "eager_input_streaming": True,
     "description": "Any of the other data tools but run_python, run on a sibling vial of the same screen (another reaction of the batch, "
                    "a duplicate or a control), named as inventory lists them. The vial has its own labels: ask for its inventory first.",
     "input_schema": {"type": "object", "properties": {"vial": {"type": "string"}, "tool": {"type": "string"},
                                                       "arguments": {"type": "object", "description": "That tool's own input."}},
                      "required": ["vial", "tool", "arguments"]}},
    {"name": "run_python", "eager_input_streaming": True,
     "description": "Run your own Python on this experiment's spectra, for a measurement no other tool gives (a line-shape fit of "
                    "overlapping signals, your own sign check of an edited map, a sum across many tubes); use the other tools for "
                    "what they do. The code runs in a fresh folder that holds, for each spectrum of the experiment, <label>.npy "
                    "(the values) and <label>.x.npy (its ppm axis, ascending for a 1D spectrum); a 2D map also has <label>.y.npy "
                    "(the F1 axis) and its values are indexed [y, x], x being F2 (the first isotope). spectra.json lists them: "
                    "{\"spectra\": [{label, kind, isotopes, timepoint, solvent, frequency_mhz, noise (what the other tools divide "
                    "by), peaks: [{ppm, ppm2 (maps), assigned: [compound labels]}]}]}; labels and shifts are those of the other "
                    "tools. numpy, scipy and matplotlib (Agg) can be imported. What it prints comes back (the first "
                    f"{MOST_DETAILED} characters; on an error the traceback); a figure saved as figure.png in that folder comes "
                    f"back as a picture (counted with view's). Each call starts afresh, nothing written is kept, and a call "
                    f"is stopped after {CODE_SECONDS:g} s.",
     "input_schema": _schema({"code": {"type": "string", "description": "Python source, run as a script."}}, ["code"])},
]
LCMS_TOOLS = ("list_components", "component_spectrum", "extract_ion_trace", "mass_spectrum", "uv_spectrum", "uv_trace",
              "isotope_pattern", "mass_differences", "explain_mass", "ion_across_vials")
BATCH_TOOLS = ("sibling", "ion_across_vials", "signal_across_vials")


def offered(lcms: bool, batch: bool, code: bool = True) -> list[dict]:
    """The data tools that can apply to one experiment: none that read an LC-MS run where there is none, none of the
    other vials outside a batch, run_python only where the chemist allows it. The 47 tools went out with every request
    of a 1H-and-2D crude; 13 of them could not apply."""
    return [tool for tool in DETAILED_TOOLS if (lcms or tool["name"] not in LCMS_TOOLS) and (batch or tool["name"] not in BATCH_TOOLS)
            and (code or tool["name"] != "run_python")]


LOOKS = {   # what a request looks at, for the chemist following a run
    "inventory": "Taking inventory of the spectra and runs", "read_trace": "Reading {spectrum} from {high_ppm} to {low_ppm} ppm",
    "integrate": "Integrating {spectrum}", "amount": "Measuring amounts against the standard in {spectrum}", "fit_lines": "Fitting lines in {spectrum} from {high_ppm} to {low_ppm} ppm",
    "list_peaks": "Listing the picked peaks of {spectrum} from {high_ppm} to {low_ppm} ppm",
    "read_map": "Reading the map {spectrum} at {f2_high_ppm} to {f2_low_ppm} by {f1_high_ppm} to {f1_low_ppm} ppm",
    "map_partners": "Reading the maps at {ppm} ppm of {spectrum}", "subtracted": "Checking what was subtracted from {spectrum}",
    "difference": "Subtracting {minus} from {spectrum} between {high_ppm} and {low_ppm} ppm",
    "predict_shifts": "Predicting the shifts of {smiles}", "assign": "Laying {smiles} against the peaks", "amount_bounds": "Bounding every compound's amount on {spectrum}", "list_components": "Listing the LC-MS components of {timepoint}",
    "component_spectrum": "Reading the LC-MS component at {retention_time_min} min of {timepoint}",
    "extract_ion_trace": "Extracting m/z {mz} ({polarity}) from the run of {timepoint}",
    "mass_spectrum": "Reading the mass spectrum at {retention_time_min} min of {timepoint} ({polarity})",
    "uv_spectrum": "Reading the UV spectrum at {retention_time_min} min of {timepoint}",
    "uv_trace": "Reading the UV chromatogram of {timepoint} at {wavelength_nm} nm", "amounts": "Reading the app's amounts and balance",
    "explain_mass": "Asking the app's proposers about the mass {neutral_mass}", "open_fragments": "Reading the fragments of the open signals",
    "map_table": "Reading the whole C-H table of the 2D maps", "stack_1h": "Stacking every 1H spectrum from {high_ppm} to {low_ppm} ppm",
    "sibling": "Looking at the sibling vial {vial} ({tool})", "zoom_1h": "Reading {spectrum} from {high_ppm} to {low_ppm} ppm",
    "isotope_pattern": "Reading the isotope pattern of m/z {mz} at {retention_time_min} min of {timepoint}",
    "mass_differences": "Comparing the masses of the components of {timepoint}",
    "find_coupling": "Looking for a coupling of {hz} Hz in {spectrum}",
    "ion_across_vials": "Extracting m/z {mz} ({polarity}) from every vial of the screen",
    "signal_across_vials": "Integrating {high_ppm} to {low_ppm} ppm in every vial of the screen",
    "fit_multiplet": "Fitting the multiplet of {spectrum} at {high_ppm} to {low_ppm} ppm with {fewest_couplings} to {most_couplings} couplings",
    "hydrogens_in_window": "Counting the hydrogens of {spectrum} from {high_ppm} to {low_ppm} ppm against the listed compounds",
    "upper_bound": "Reading how much {spectrum} could hide from {high_ppm} to {low_ppm} ppm",
    "lookup_signals": "Looking up a set of signals in the residue table and the shift index",
    "check_candidate": "Checking {compound} against every spectrum and run",
    "cross_peak_at": "Looking for an HSQC cross-peak at {h_ppm} / {c_ppm} ppm",
    "partners_of": "Listing what a bond cleavage of {compound} would make",
    "unit_ledger": "Adding up the units of each starting material in the compounds given",
    "view": "Looking at {spectrum} from {high_ppm} to {low_ppm} ppm", "pick_window": "Picking {spectrum} again from {high_ppm} to {low_ppm} ppm",
    "run_python": "Running its own Python on the spectra"}


def describe(name: str, given) -> str:
    """What one data request looks at, in a phrase for the chemist following the run."""
    try:
        return LOOKS[name].format(**given)
    except Exception:   # an unknown tool or cut arguments: the model is told so by ``answer``
        return f"Asking for {name}"


def answer(path, name: str, given, most: int = MOST_RESULT, kept: dict | None = None) -> tuple[str, bool]:
    """(what one tool gives, whether it failed), read through a connection of its own to the experiment at ``path``.
    A call with the wrong arguments or one that fails says so to the model, which may ask again. ``most``: the
    characters of an answer. ``kept``: a dict the caller holds through one run, in which each experiment's packet is
    kept while its revision stands (building it takes seconds and a detailed analysis asks a hundred times)."""
    from . import consult
    from .store import Store

    if name not in RUN:
        return f"There is no tool {name}.", True
    if not isinstance(given, dict):   # an input cut part-way arrives unparsed: the model is told, nothing runs
        return "The arguments could not be read as JSON; ask again.", True
    try:
        with Store(path) as store:
            key = (str(store.path), store.revision)
            if kept is None or key not in kept:
                data = consult.packet(store)
                if kept is not None:
                    kept[key] = data
            data = data if kept is None else kept[key]
            try:   # only arguments that do not fit the tool are the model's to fix; a fault inside it is the app's
                inspect.signature(RUN[name]).bind(store, data, **given)
            except TypeError as error:
                return f"Wrong arguments for {name}: {error}.", True
            said = RUN[name](store, data, **given)
            return said if len(said) <= most else said[:most] + "\n[cut at this length: ask for less at a time]", False
    except Exception as error:   # said to the model in one sentence; a tool never stops the look
        return f"{name} failed: {error}", True
