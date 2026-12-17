"""Measured first-order splitting: optional positive support, never absence evidence.

Mnova measures the multiplets when it is installed and licensed; otherwise the app's own line fitting does.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from .models import input_hash, new_id, timestamp
from .processed_spectra import effective_experiment, ensure_processing
from .processing import normalize_solvent
from .spectral_screen import noise_sd

METHOD = "mnova-observed-splitting-v1"
BUILT_IN_METHOD = "line-fit-multiplets-v1"   # multiplets.METHOD
SUPPORT_POLICY = "positive-only-resolved-splitting-v1"
KIND = "experimental-splitting"
# Analyze's own measurement of a 1H-only timepoint, kept apart from the chemist's (``KIND``): only the comparison's
# resolved-multiplet rule reads it, so the viewer, the fragments and the consultation's question are what they were
# (measuring into ``KIND`` changed the consultation's 1H table for every analysis)
VERDICT_KIND = "verdict-splitting"
VALLEY = .75            # the deepest point between two lines must fall under this share of the smaller one...
VALLEY_CLEAN = .97      # ...or under this one when the lines' heights match first order within CLEAN_INTENSITY
CLEAN_INTENSITY = .05   # (the amide N-H t of a 1H-only crude: valleys .93 and .95, heights .279/.466/.255 against 1:2:1)
FLOOR_SHARE = .001      # a resolved multiplet's integral against the spectrum's largest: on two real crudes 23 noise
                        # "multiplets" stood at 0.047 % or less, every real one at 0.148 % or more
LIMITATION = ("Supporting evidence only. Unresolved, overlapping, missing or different splitting adds no penalty. "
              "Similar J values do not establish a common compound; proposed groups remain tentative.")


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def capture(store, experiment_id, method=METHOD):
    original = store.get("experiment", experiment_id)
    experiment = effective_experiment(store, original)
    frequency = experiment.get("axes", [{}])[0].get("frequency_mhz")
    if experiment.get("dimension") != 1 or experiment.get("isotopes") != ["1H"]:
        raise ValueError("Experimental splitting currently supports 1D proton spectra.")
    if not _finite(frequency) or frequency <= 0:
        raise ValueError("Set the acquired proton frequency in MHz before measuring J values.")
    consumed = {"method": method, "experiment_id": experiment_id,
        "source_data_hash": original["data_hash"], "source_axis_hash": original["axes"][0]["values_hash"],
        "data_hash": experiment["data_hash"], "axis_hash": experiment["axes"][0]["values_hash"],
        "frequency_mhz": frequency, "solvent": normalize_solvent(experiment.get("solvent")),
        "processing_id": experiment.get("processing_id"), "decoupling": experiment.get("decoupling")}
    return dict(consumed, input_hash=input_hash(consumed))


def current_result(store, experiment_id):
    return _current(store, experiment_id, KIND)


def current_verdict(store, experiment_id):
    """Analyze's own measurement of this spectrum (``VERDICT_KIND``), when current."""
    return _current(store, experiment_id, VERDICT_KIND)


def _current(store, experiment_id, kind):
    """The current measurement of ``kind``; on a spectrum whose app peaks the chemist cleared, with only the
    multiplets that hold one of the chemist's picks (``screening_workflow.focus``)."""
    from .screening_workflow import focus, holding_picks
    for method in (METHOD, BUILT_IN_METHOD):   # Mnova's measurement is used when both exist
        try:
            key = capture(store, experiment_id, method)["input_hash"]
        except (ValueError, KeyError):
            return None
        records = store.list(kind, input_hash=key, status="completed")
        if records:
            record = records[-1]
            picks = focus(store, store.get("experiment", experiment_id))
            if picks is not None:
                multiplets = holding_picks(record["bundle"].get("multiplets", []), picks)
                record = dict(record, bundle=dict(record["bundle"], multiplets=multiplets))
            return record
    return None


def measure_for_verdict(store, experiment_ids, cancelled, say=print):
    """Measure, with the app's own line fitting, the multiplets of these 1D 1H spectra (a timepoint with no HSQC, 13C
    or COSY, where the 1H spectrum alone gives the word) that have no current measurement of either kind, into
    ``VERDICT_KIND``. A spectrum that cannot be measured is named through ``say`` and the analysis goes on. Returns
    how many were measured."""
    done = 0
    for experiment_id in experiment_ids:
        try:
            if current_result(store, experiment_id) is None and current_verdict(store, experiment_id) is None:
                _built_in(store, experiment_id, cancelled, kind=VERDICT_KIND)
                done += 1
        except ValueError as error:
            name = (store.get("experiment", experiment_id) or {}).get("name") or "a 1H spectrum"
            say(f"The multiplets of {name} were not measured: {str(error).rstrip('.')}.")
    return done


def runtime_status(settings=None):
    from .adapters.native_couplings import runtime_status as native_status
    value = native_status(settings)
    if not value.get("available"):
        return value
    value["script"] = str(Path(value["script"]).with_name("analyze_splitting.qs"))
    value["available"] = os.name == "nt" and Path(value["executable"]).is_file() and Path(value["script"]).is_file()
    value["reason"] = "Experimental splitting requires installed Mnova 17 with an active NMR license."
    return value


def _native(request, directory, cancelled, progress=None, timeout=120):
    from .adapters.native_couplings import _native_slot, CouplingCancelled
    directory = Path(directory) / request["request_id"]
    directory.mkdir(parents=True, exist_ok=False)
    if "," in str(directory):
        raise ValueError("Mnova's script launcher needs a project path without commas.")
    (directory / "request.json").write_text(json.dumps(request, allow_nan=False), encoding="utf8")
    if progress:
        progress("Waiting for Mnova experimental multiplet analysis")
    with _native_slot(cancelled):
        if progress:
            progress("Measuring experimental splitting · Mnova")
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0
        env = dict(os.environ)
        env.pop("QT_QPA_PLATFORM", None)
        process = subprocess.Popen([request["runtime"]["executable"], request["runtime"]["script"], "-sf",
            "shiftHappensSplitting," + directory.resolve().as_posix()], env=env, startupinfo=startup)
        raw, start = None, time.monotonic()
        try:
            while time.monotonic() - start < timeout:
                if cancelled.wait(.1):
                    raise CouplingCancelled("Experimental splitting cancelled.")
                try:
                    raw = json.loads((directory / "result.json").read_text(encoding="utf8"))
                except (OSError, ValueError):
                    pass
                if raw and (raw.get("completed") or raw.get("error")):
                    return raw
                if process.poll() is not None:
                    break
            raise ValueError("Mnova did not return experimental multiplets. Check its NMR license or retry.")
        finally:
            if process.poll() is None:
                try:
                    process.wait(timeout=3 if raw and raw.get("completed") else .2)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)


def _canonical_js(values, tolerance=.08):
    """Collapse numerical jitter within repeated equivalent-spin couplings."""
    groups = []
    for value in sorted(abs(j) for j in values):
        if groups and value - min(groups[-1]) <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [float(np.mean(group)) for group in groups for _ in group]


def qualify_multiplets(raw, x, y, frequency):
    """Require actually resolved lines, S/N, spacing and roughly first-order weights."""
    from .comparison import split_lines
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    step_hz = float(np.median(np.diff(x)) * frequency)
    noise = max(noise_sd(y), float(np.max(np.abs(y))) * 1e-10, 1e-30)
    peak_lookup = {p["id"]: p for p in raw.get("peaks", [])}
    rows = []
    for source in raw.get("multiplets", []):
        center, bounds, js = source.get("ppm"), source.get("range_ppm", []), source.get("couplings_hz", [])
        if (not _finite(center) or len(bounds) != 2 or not all(_finite(v) for v in bounds)
                or not x[0] <= center <= x[-1]):
            continue
        low, high = sorted(bounds)
        mask = (x >= low) & (x <= high)
        region_x, region_y = x[mask], y[mask]
        row = {"id": source["id"], "ppm": center, "range_ppm": [low, high],
               "category": str(source.get("category", "m")), "couplings_hz": [], "support_eligible": False,
               "quality": "Review", "reason": "Splitting is unresolved or complex; neutral in ranking.",
               "integral": float(np.trapezoid(np.maximum(region_y, 0), region_x)) if len(region_x) > 1 else 0.,
               "integral_unit": "relative positive area (a.u. × ppm); not proton count or concentration",
               "sample_spacing_hz": step_hz}
        rows.append(row)
        if not isinstance(js, list) or len(js) > 8 or any(not _finite(j) or not 0 < abs(j) <= 100 for j in js):
            continue
        row["couplings_hz"] = _canonical_js(js)
        if not js:
            row.update(quality="No resolved J", reason="A singlet or unresolved splitting adds no J support and no penalty.")
            continue
        if row["category"].lower() in {"m", "br", "bs", "s"} or len(region_x) < 8:
            continue
        if min(abs(j) for j in js) < max(.3, 2.5 * step_hz):
            row["reason"] = "J is too close to the sampled resolution; neutral in ranking."
            continue
        lines = split_lines(center, row["couplings_hz"], frequency)
        # Very close modeled lines are unresolvable on this grid.
        if any((b[0]-a[0])*frequency < 2.5*step_hz for a, b in zip(lines, lines[1:])):
            continue
        picked = sorted((peak_lookup[p] for p in source.get("peak_ids", []) if p in peak_lookup), key=lambda p: p["ppm"])
        if len(picked) != len(lines) or not 2 <= len(lines) <= 32:
            row["reason"] = "Line count is ambiguous or overlapping; neutral in ranking."
            continue
        if any(abs(p["ppm"]-line[0])*frequency > max(.4, 2*step_hz) for p, line in zip(picked, lines)):
            row["reason"] = "Observed lines do not resolve a clear first-order pattern; neutral in ranking."
            continue
        indices = [int(np.argmin(abs(x-p["ppm"]))) for p in picked]
        heights = np.array([y[i] for i in indices])
        if min(heights) < 8*noise:
            row["reason"] = "Some splitting lines have low signal-to-noise; neutral in ranking."
            continue
        weights = np.array([line[1] for line in lines])
        off = float(np.max(abs(heights/heights.sum()-weights/weights.sum())))
        # broadened lines (an amide N-H's) leave shallow valleys; their intensities still stand in first-order ratio,
        # which overlapped lines from different multiplets rarely do
        valley = VALLEY_CLEAN if off <= CLEAN_INTENSITY else VALLEY
        if any(np.min(y[a:b+1]) > valley*min(y[a], y[b]) for a, b in zip(indices, indices[1:])):
            row["reason"] = "Splitting lines overlap too strongly to resolve; neutral in ranking."
            continue
        if off > .18:
            row["reason"] = "Line intensities suggest overlap or strong coupling; neutral in ranking."
            continue
        row.update(quality="Resolved", support_eligible=True, line_ppm=[p["ppm"] for p in picked],
                   minimum_snr=float(min(heights)/noise),
                   reason="Resolved first-order splitting; may add positive support, never a penalty.")
    largest = max((row["integral"] for row in rows), default=0.)
    for row in rows:   # a multiplet this small beside the spectrum's largest is a baseline wiggle or a satellite
        if row["support_eligible"] and row["integral"] < FLOOR_SHARE * largest:
            row.update(support_eligible=False, quality="Review",
                       reason=f"Under {FLOOR_SHARE:.1%} of the spectrum's largest multiplet; neutral in ranking.")
    for row in rows:
        if row["support_eligible"] and any(other is not row and max(row["range_ppm"][0], other["range_ppm"][0]) <
                min(row["range_ppm"][1], other["range_ppm"][1]) for other in rows):
            row.update(support_eligible=False, quality="Review", reason="Multiplet regions overlap; neutral in ranking.")
    return rows


def normalize_result(raw, request):
    if (not isinstance(raw, dict) or raw.get("error") or not raw.get("completed")
            or raw.get("request_id") != request["request_id"] or raw.get("input_hash") != request["input_hash"]
            or not str(raw.get("mnova_version", "")).startswith("17.") or raw.get("nucleus") != "1H"):
        raise ValueError((raw.get("error") if isinstance(raw, dict) else None) or "Unexpected experimental multiplet receipt.")
    settings = raw.get("settings", {})
    required = {"PP.Apply": True, "PP.Method": "Standard", "PP.NoiseFactor": 6,
                "PP.PeakType": "Positive", "PP.Parabolic": True, "Mult.Apply": True, "Mult.calcMethod": "Sum"}
    if (any(settings.get(key) != value for key, value in required.items())
            or not _finite(settings.get("Mult.MinArea")) or abs(settings["Mult.MinArea"]-.05) > 1e-6):
        raise ValueError("Mnova did not confirm the requested peak-picking and multiplet settings.")
    x, y = np.array(request["x"]), np.array(request["y"])
    staged, analyzed = np.asarray(raw.get("staged_data", [])), np.asarray(raw.get("analyzed_data", []))
    scale = max(float(np.max(abs(y))), 1e-30)
    # Qt's script array serialization rounds numeric values. Qualify that bounded
    # conversion and verify that processing itself left the staged trace intact.
    if (staged.shape != y.shape or analyzed.shape != y.shape
            or not np.isfinite(staged).all() or float(np.max(abs(staged-y))) > scale*5e-6
            or not np.array_equal(staged, analyzed)):
        raise ValueError("Mnova changed the staged spectral intensities; experimental support was not applied.")
    ends = raw.get("axis_endpoints", [])
    if (len(ends) != 2 or not np.allclose(ends, [x[0], x[-1]], rtol=0, atol=max(1e-6, abs(x[1]-x[0])*.02))
            or not _finite(raw.get("frequency_mhz"))
            or abs(raw["frequency_mhz"]-request["frequency_mhz"]) > .01):
        raise ValueError("Mnova's ppm axis or frequency differs from the acquired trace.")
    rows = qualify_multiplets(raw, x, y, request["frequency_mhz"])
    return {"method": METHOD, "engine": "Mnova experimental multiplet analysis", "mnova_version": raw["mnova_version"],
            "multiplets": rows, "resolved_count": sum(r["support_eligible"] for r in rows),
            "settings": raw["settings"], "supporting_only": True, "negative_evidence": False,
            "native_roundtrip_relative_error": float(np.max(abs(staged-y))/scale), "limitation": LIMITATION}


def analyze(store, experiment_id, cancelled, progress=None, settings=None):
    from .adapters.native_couplings import CouplingCancelled
    ensure_processing(store, experiment_id)
    captured = capture(store, experiment_id)
    cached = current_result(store, experiment_id)
    if cached:
        return cached
    runtime = runtime_status(settings)
    if not runtime["available"]:
        return _built_in(store, experiment_id, cancelled, progress)
    x, y = store.read_array(captured["axis_hash"]), store.read_array(captured["data_hash"])
    if (len(x) < 16 or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.allclose(np.diff(x), x[1]-x[0], rtol=1e-5, atol=1e-10)):
        raise ValueError("Native multiplet analysis needs an evenly sampled finite 1D trace.")
    if x[0] < x[-1]:
        x, y = x[::-1], y[::-1]
    request = dict(captured, schema_version=1, request_id=new_id(), runtime=runtime, x=x.tolist(), y=y.tolist())
    raw = _native(request, store.path / ".native-splitting-jobs", cancelled, progress)
    bundle = normalize_result(raw, request)
    with store.transaction():
        if cancelled.is_set():
            raise CouplingCancelled("Experimental splitting cancelled; no support was applied.")
        if capture(store, experiment_id) != captured:
            raise ValueError("The spectrum or its processing changed; measure splitting again.")
        return store.put(KIND, dict(captured, status="completed", bundle=bundle, created_at=timestamp(),
            raw_response_hash=store.write_artifact(json.dumps(raw, allow_nan=False).encode(), ".json")))


def _built_in(store, experiment_id, cancelled, progress=None, kind=KIND):
    """Measure multiplets with the app's own line fitting and qualify them by the same rules as Mnova's."""
    from .adapters.native_couplings import CouplingCancelled
    from .multiplets import measure, peak_list
    captured = capture(store, experiment_id, BUILT_IN_METHOD)
    if progress:
        progress("Measuring experimental splitting · line fitting")
    x, y = store.read_array(captured["axis_hash"]), store.read_array(captured["data_hash"])
    raw = measure(x, y, captured["frequency_mhz"])
    rows = qualify_multiplets(raw, x, y, captured["frequency_mhz"])
    areas = {value["id"]: value["fitted_area"] for value in raw["multiplets"]}
    for row in rows:   # the fitted lines' area includes the tails a fixed integration range cuts off
        row.update(integral=areas[row["id"]],
                   integral_unit="relative area of the fitted lines (a.u. × ppm); not proton count or concentration")
    bundle = {"method": BUILT_IN_METHOD, "engine": "Built-in line fitting", "multiplets": rows,
              "resolved_count": sum(row["support_eligible"] for row in rows),
              "settings": dict(raw["parameters"], line_fit=raw["line_fit"]), "supporting_only": True, "negative_evidence": False,
              "peak_list": peak_list(rows, captured["frequency_mhz"], store.get("experiment", experiment_id).get("solvent") or ""),
              "limitation": LIMITATION + " Lines are fitted as Lorentzians; two unrelated singlets a few hertz apart read "
                            "as a doublet, and ¹³C satellites of a strong multiplet are listed as multiplets of their own."}
    with store.transaction():
        if cancelled.is_set():
            raise CouplingCancelled("Experimental splitting cancelled; no support was applied.")
        if capture(store, experiment_id, BUILT_IN_METHOD) != captured:
            raise ValueError("The spectrum or its processing changed; measure splitting again.")
        return store.put(kind, dict(captured, status="completed", bundle=bundle, created_at=timestamp()))


def expected_patterns(store, candidate_id, source, experiment):
    from .comparison import prediction_peaks, supplied_couplings
    from .adapters.native_couplings import matching_prediction, pattern_for_peak
    from . import first_order
    native = (matching_prediction(store, candidate_id, experiment.get("solvent"))
              if store.list("coupling-prediction", candidate_id=candidate_id, status="completed") else None)
    bundle = source.get("bundle", {})
    peaks = prediction_peaks(bundle.get("resonances", {}).get("1H", []))
    candidate = store.get("candidate", candidate_id) or {}
    # where no model gives J (CSP5, NMRNet, nmrshiftdb2), the first-order pattern from the structure, as a chemist reads it
    drawn = first_order.patterns(store.get("molecule", candidate.get("molecule_id")) if candidate.get("molecule_id") else None,
                                 peaks, (experiment.get("axes") or [{}])[0].get("frequency_mhz"))
    result = []
    for peak in peaks:
        js, description = supplied_couplings(peak, bundle, "1H")
        native_pattern = pattern_for_peak(peak, native["bundle"]) if native else None
        if native_pattern:
            js, description = native_pattern["couplings_hz"], "Mnova / Modgraph predicted J"
        ranges = None
        if not js and peak["marker_index"] in drawn:
            js, ranges, hydrogens = (drawn[peak["marker_index"]][key] for key in ("couplings_hz", "j_ranges", "hydrogens"))
            description = "First-order pattern from the structure (n + 1 rule, J class ranges)"
        if js:
            result.append({"ppm": peak["ppm"], "marker_index": peak["marker_index"], "atom_ids": peak["atom_ids"],
                "couplings_hz": js if ranges else _canonical_js(js), "prediction_id": source["id"],
                "coupling_prediction_id": native["id"] if native_pattern else None, "source": description,
                **({"j_ranges": ranges, "hydrogens": hydrogens} if ranges else {})})
    return {"patterns": result, "couplings": native["bundle"].get("couplings", []) if native else bundle.get("couplings", [])}


def support_for_candidate(patterns, measurement, tolerance_ppm, excluded_windows=()):
    """One-to-one matches only; any nonmatch contributes exactly zero."""
    options = []
    measured = measurement["bundle"]["multiplets"]
    for observed in measured:
        if not observed.get("support_eligible") or any(
                max(observed["range_ppm"][0], a) <= min(observed["range_ppm"][1], b) for a, b in excluded_windows):
            continue
        for expected in patterns["patterns"]:
            js = sorted(expected["couplings_hz"])
            measured_js = sorted(observed["couplings_hz"])
            tolerance_hz = max(1., observed["sample_spacing_hz"]*2)
            if expected.get("j_ranges"):   # a first-order pattern: each measured J inside its class's range, smallest with smallest
                fits = all(low - tolerance_hz / 2 <= j <= high + tolerance_hz / 2 for j, (low, high) in zip(measured_js, expected["j_ranges"]))
            else:
                fits = all(abs(a-b) <= tolerance_hz for a, b in zip(js, measured_js))
            if abs(expected["ppm"]-observed["ppm"]) <= tolerance_ppm and len(js) == len(measured_js) and fits:
                options.append((abs(expected["ppm"]-observed["ppm"]), observed, expected, tolerance_hz))
    result, used_measured, used_expected = [], set(), set()
    for _, observed, expected, tolerance_hz in sorted(options, key=lambda option: option[0]):
        if observed["id"] in used_measured or expected["marker_index"] in used_expected:
            continue
        used_measured.add(observed["id"])
        used_expected.add(expected["marker_index"])
        result.append({"multiplet_id": observed["id"], "measurement_id": measurement["id"],
            "experiment_id": measurement["experiment_id"], "observed_ppm": observed["ppm"],
            "range_ppm": observed["range_ppm"], "category": observed["category"],
            "measured_couplings_hz": observed["couplings_hz"], "expected_couplings_hz": expected["couplings_hz"],
            "predicted_ppm": expected["ppm"], "marker_index": expected["marker_index"],
            "atom_ids": expected["atom_ids"], "prediction_id": expected["prediction_id"],
            **({"hydrogens": expected["hydrogens"]} if expected.get("hydrogens") else {}),
            "coupling_prediction_id": expected.get("coupling_prediction_id"), "j_tolerance_hz": tolerance_hz,
            "tentative": True})
    links = []
    for i, first in enumerate(result):
        for second in result[i+1:]:
            if any((pair[0] in first["atom_ids"] and pair[1] in second["atom_ids"] or
                    pair[1] in first["atom_ids"] and pair[0] in second["atom_ids"])
                   for coupling in patterns.get("couplings") or [] for pair in coupling.get("atom_pairs", []) if len(pair) == 2):
                links.append({"multiplet_ids": [first["multiplet_id"], second["multiplet_id"]],
                              "reason": "Both resolved patterns fit mutually coupled protons in this candidate; tentative grouping."})
    return result, links


def apply_support(rows, captured):
    details = captured.get("experimental_splitting", {})
    expected = captured.get("splitting_patterns", {})
    for row in rows:
        matches, links = [], []
        if row.get("eligible"):
            for experiment_id, measurement in details.items():
                patterns = expected.get(row["candidate_id"], {}).get(experiment_id)
                if not patterns:
                    continue
                found, connections = support_for_candidate(patterns, measurement, captured["tolerances"]["1H"],
                    captured.get("exclusions", {}).get(experiment_id, {}).get("windows_ppm", []))
                matches.extend(found)
                links.extend(connections)
        row["splitting_support"] = {"policy": SUPPORT_POLICY, "matches": matches, "suggested_links": links,
            "matched_count": len(matches), "bonus_points": min(6., 1.5*len(matches)), "negative_evidence": False,
            "status": "Supporting matches" if matches else "Neutral", "limitation": LIMITATION}
        if row.get("eligible"):
            row.setdefault("shift_only_score", row["screening_score"])
            row["screening_score"] = round(min(100., row["screening_score"] + row["splitting_support"]["bonus_points"]), 1)
    groups = {}
    for row in rows:
        if row.get("eligible"):
            groups.setdefault(row["comparison_group"], []).append(row)
    for group in groups.values():
        ordered = sorted(group, key=lambda row: (-row["screening_score"], row["candidate_id"]))
        for row in ordered:
            row["screening_rank"] = 1 + sum(other["screening_score"] > row["screening_score"] for other in ordered)
