"""Saved spectrum comparison workspaces.

Comparison traces are display estimates, not mixture assignments. Immutable
experimental snapshots are never rewritten by this module.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import numpy as np

from .models import timestamp
from .processing import normalize_solvent


STATE_KIND = "comparison"
COLORS = ("#0e938e", "#d67a32", "#397aca", "#b45070", "#73913d", "#7054ae")


def _number(value: Any, *, positive=False) -> float:
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or (value <= 0 if positive else value < 0)):
        raise ValueError("Intensity scales must be finite and positive.")
    if value > 1000:
        raise ValueError("Intensity scales must not exceed 1000.")
    return float(value)


def load_state(store, experiment_id: str) -> dict:
    """Reopen controls belonging to this experiment, with an empty first view."""
    store.get("experiment", experiment_id)
    records = store.list(STATE_KIND, id=experiment_id)
    if records:
        return deepcopy(records[-1])
    return {"id": experiment_id, "experiment_id": experiment_id, "schema_version": 1,
            "mode": "stacked", "experimental_gain": 1.0, "components": [],
            "outline_matches": False, "baseline_enabled": True, "alignment_enabled": True,
            "processing": {"baseline": True, "alignment": True, "solvent_override": None,
                           "manual_peak_ppm": None, "solvent_confirmed": False},
            "gain": 1.0, "gains": {}, "globalgain": 1.0,
            "selected_candidate_id": None, "selected_peak": None}


def save_state(store, experiment_id: str, state: dict) -> dict:
    """Save display choices immediately, without changing scientific evidence."""
    store.get("experiment", experiment_id)
    value = deepcopy(state)
    value.update(id=experiment_id, experiment_id=experiment_id, schema_version=1)
    if value.get("mode", "stacked") not in ("stacked", "overlay"):
        raise ValueError("Comparison mode must be stacked or overlay.")
    value["mode"] = value.get("mode", "stacked")
    value.setdefault("gain", 1.0)
    value["experimental_gain"] = _number(value.get("experimental_gain", 1), positive=True)
    seen = set()
    for index, component in enumerate(value.setdefault("components", [])):
        candidate_id = component.get("candidate_id")
        store.get("candidate", candidate_id)
        if candidate_id in seen:
            raise ValueError("A compound can occur only once in a comparison.")
        seen.add(candidate_id)
        component["scale"] = _number(component.get("scale", 1), positive=True)
        component["visible"] = bool(component.get("visible", True))
        component.setdefault("color", COLORS[index % len(COLORS)])
    value["updated_at"] = timestamp()
    return store.put(STATE_KIND, value)


def ensure_default_components(store, experiment_id: str) -> dict:
    """Add scheme products/reactants once per experiment; respect later removals."""
    from rdkit import Chem
    scheme_structures = set()
    for reaction in store.list("reaction"):
        for smiles in reaction.get("products", []) + reaction.get("reactants", []):
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                scheme_structures.add(Chem.MolToSmiles(mol, isomericSmiles=True))
    roles = {"intended product", "product", "starting material", "reactant", "amino-acid partner"}
    with store.transaction():
        state = load_state(store, experiment_id)
        if store.get("experiment", experiment_id).get("dimension") != 1:
            return state
        seen = set(state.get("default_candidate_ids", []))
        existing = {c["candidate_id"] for c in state["components"]}
        changed = False
        for candidate in store.list("candidate"):
            candidate_roles = {str(candidate.get("role", "")).lower()}
            candidate_roles.update(str(p.get("role", "")).lower()
                                   for p in candidate.get("generation_provenance", []) if isinstance(p, dict))
            if not candidate.get("included", True):
                continue
            mol = Chem.MolFromSmiles(candidate.get("smiles", ""))
            in_scheme = mol is not None and Chem.MolToSmiles(mol, isomericSmiles=True) in scheme_structures
            if not (candidate_roles & roles or in_scheme) or candidate["id"] in seen:
                continue
            seen.add(candidate["id"])
            changed = True
            if candidate["id"] not in existing:
                state["components"].append({"candidate_id": candidate["id"], "scale": 1., "visible": True})
                existing.add(candidate["id"])
        if changed:
            state["default_candidate_ids"] = sorted(seen)
            return save_state(store, experiment_id, state)
        return state


def _target_arrays(store, experiment_id, x=None, y=None, state=None):
    experiment = store.get("experiment", experiment_id)
    # Lazy import: processing persistence uses this module's saved state.
    from .processed_spectra import effective_experiment
    experiment = effective_experiment(store, experiment)
    processing = (state or load_state(store, experiment_id)).get("processing", {})
    if processing.get("solvent_override") and processing.get("solvent_confirmed"):
        experiment = dict(experiment, solvent=processing["solvent_override"])
    if experiment.get("dimension") != 1:
        raise ValueError("Compound comparison currently requires a 1D spectrum.")
    axis = np.asarray(x if x is not None else store.read_array(
        experiment["axes"][0]["values_hash"]), dtype=np.float64)
    data = np.asarray(y if y is not None else store.read_array(
        experiment["data_hash"]), dtype=np.float64)
    if (axis.ndim != 1 or len(axis) < 2 or axis.shape != data.shape
            or not np.isfinite(axis).all() or not np.isfinite(data).all()
            or not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0))):
        raise ValueError("Comparison needs matching finite traces on a monotonic ppm axis.")
    return experiment, axis, data


def _solvent(experiment):
    return experiment.get("solvent") or experiment.get("metadata", {}).get("solvent")


def _prediction_solvent(prediction):
    bundle = prediction.get("bundle", {})
    return (bundle.get("accepted_solvent") or bundle.get("solvent")
            or prediction.get("solvent") or prediction.get("inputs", {}).get("solvent")
            or bundle.get("raw_response", {}).get("csp5", {}).get("sample_solvent")
            or bundle.get("raw_response", {}).get("nmrnet", {}).get("requested_solvent"))


def prediction_for_experiment(store, candidate_id: str, experiment: dict) -> dict | None:
    """Select the most recent completed result for this nucleus AND solvent."""
    solvent = normalize_solvent(_solvent(experiment))
    isotope = experiment.get("isotopes", [None])[0]
    if not solvent:
        return None
    completed = [item for item in store.list("prediction", candidate_id=candidate_id)
                 if item.get("status") == "completed"
                 and normalize_solvent(_prediction_solvent(item)) == solvent
                 and item.get("bundle", {}).get("resonances", {}).get(isotope)]
    if completed:
        return completed[-1]
    literature = [item for item in store.list("literature-reference", candidate_id=candidate_id)
                  if item.get("active", True)
                  and normalize_solvent(item.get("accepted_solvent") or item.get("solvent")) == solvent
                  and item.get("resonances", {}).get(isotope)]
    if literature:
        item = literature[-1]
        return {"id": item["id"], "candidate_id": candidate_id, "status": "completed",
                "source_kind": "literature-reference", "provider": "Published reference",
                "bundle": item}
    return None


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def supplied_standard_deviation(row):
    """Read the provider's SD (legacy uncertainty_ppm stores SD); never infer it."""
    value = row.get("shift_std_ppm", row.get("uncertainty_ppm"))
    return float(value) if _finite(value) and value >= 0 else None


def prediction_peaks(rows: list[dict]) -> list[dict]:
    """Carry only atom-level error information actually returned by a source."""
    result = []
    for index, row in enumerate(rows):
        center, bounds = row.get("shift_ppm"), row.get("ppm_range")
        if not _finite(center):
            if (isinstance(bounds, (tuple, list)) and len(bounds) == 2
                    and all(_finite(value) for value in bounds)):
                center = sum(bounds) / 2
            else:
                continue
        peak = {"ppm": float(center), "shift_ppm": float(center), "marker_index": index,
                "atom_ids": deepcopy(row.get("atom_ids", [])),
                "provider_indices": deepcopy(row.get("provider_indices", [])),
                "weight": float(row["weight"]) if _finite(row.get("weight")) and row["weight"] > 0 else 1.0,
                "resonance": deepcopy(row)}
        sigma = supplied_standard_deviation(row)
        if sigma is not None:
            peak.update(uncertainty_ppm=sigma, shift_std_ppm=sigma,
                        uncertainty_kind="Estimated model SD (±1 SD); not a confidence interval or standard error")
            if sigma > 0:
                peak["uncertainty_window"] = [float(center-sigma), float(center+sigma)]
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and all(_finite(v) for v in bounds):
            peak["reported_range"] = sorted(float(v) for v in bounds)
        result.append(peak)
    return result


def split_lines(center, couplings, frequency):
    """First-order spin-1/2 lines from supplied J values, never inferred J values."""
    if not _finite(frequency) or frequency <= 0:
        raise ValueError("Splitting needs the acquired nucleus frequency in MHz.")
    if (not isinstance(couplings, list) or len(couplings) > 8
            or any(not _finite(j) or not 0 < abs(j) <= 1000 for j in couplings)):
        raise ValueError("Enter at most eight finite, nonzero J values in Hz (up to 1000 Hz).")
    lines = [(float(center), 1.0)]
    for j in couplings:
        offset = abs(j) / (2 * frequency)
        lines = [(position + sign * offset, weight / 2)
                 for position, weight in lines for sign in (-1, 1)]
    merged = {}
    for position, weight in lines:
        key = round(position, 12)
        merged[key] = merged.get(key, 0) + weight
    return sorted(merged.items())


def supplied_couplings(peak, bundle, isotope):
    """Use reported multiplets or mapped homonuclear proton J values only."""
    row = peak.get("resonance", {})
    multiplicity = row.get("multiplicity", "").lower()
    count = {"d": 1, "t": 2, "q": 3, "quint": 4, "sext": 5, "sept": 6}.get(multiplicity)
    j = row.get("coupling_hz")
    if count and _finite(j) and 0 < abs(j) <= 1000:
        return [j] * count, "Reported J and multiplicity; first-order spin-1/2 approximation"
    if isotope != "1H" or not peak.get("atom_ids"):
        return [], None
    patterns = []
    for atom in peak["atom_ids"]:
        partners = {}
        for coupling in bundle.get("couplings") or []:
            if coupling.get("nuclei") != [1, 1] or not _finite(coupling.get("coupling_hz")):
                continue
            for pair in coupling.get("atom_pairs", []):
                if len(pair) != 2 or atom not in pair:
                    continue
                other = pair[1] if pair[0] == atom else pair[0]
                if other not in peak["atom_ids"]:
                    partners[other] = coupling["coupling_hz"]
        patterns.append(sorted(abs(j) for j in partners.values() if 0 < abs(j) <= 1000))
    if patterns and patterns[0] and len(patterns[0]) <= 8 and all(p == patterns[0] for p in patterns):
        return patterns[0], "Provider-supplied J values; first-order approximation; coupling coverage may be incomplete"
    return [], None


def _profile(axis, peaks, isotope, frequency=None):
    """One-Hz display lines; supplied couplings give a first-order approximation."""
    result = np.zeros_like(axis, dtype=float)
    step = float(np.median(np.abs(np.diff(axis))))
    # FWHM 1 Hz when the acquisition frequency is known, with adequate sampling.
    width = 1 / (frequency * 2.35482) if _finite(frequency) and frequency > 0 else (.001 if isotope == "1H" else .01)
    sigma = max(step * .6, width)
    for peak in peaks:
        bounds = peak.get("reported_range")
        if bounds and bounds[1] > bounds[0]:
            selected = (axis >= bounds[0]) & (axis <= bounds[1])
            result[selected] += peak["weight"]
        else:
            # Limit each line calculation to local support, important for large traces.
            lines = peak.get("lines_ppm", [(peak["ppm"], 1.0)])
            for position, weight in lines:
                selected = np.abs(axis - position) <= sigma * 5
                result[selected] += peak["weight"] * weight * np.exp(-.5 * ((axis[selected]-position)/sigma)**2)
    maximum = float(np.max(np.abs(result)))
    return result / maximum if maximum else result


def build_component(store, experiment_id: str, component: dict, *, x=None, y=None, state=None) -> dict:
    """Build a single comparison trace on the target's current display axis."""
    experiment, axis, data = _target_arrays(store, experiment_id, x, y, state)
    candidate = store.get("candidate", component["candidate_id"])
    result = {"candidate_id": candidate["id"], "name": candidate.get("name", "Compound"),
              "label": candidate.get("name", "Compound"),
              "scale": _number(component.get("scale", 1), positive=True),
              "visible": bool(component.get("visible", True)), "color": component.get("color", COLORS[0])}
    prediction = prediction_for_experiment(store, candidate["id"], experiment)
    if not prediction:
        result.update(source_kind="unavailable", source_id=None, label="Needs matching-solvent shifts",
                      x=axis.copy(), y=np.zeros_like(axis), peaks=[],
                      warnings=["No completed prediction for this spectrum's nucleus and solvent."])
        return result
    bundle = prediction["bundle"]
    isotope = experiment["isotopes"][0]
    peaks = prediction_peaks(bundle.get("resonances", {}).get(isotope, []))
    frequency = experiment.get("axes", [{}])[0].get("frequency_mhz")
    from .adapters.native_couplings import matching_prediction, pattern_for_peak
    coupling = (matching_prediction(store, candidate["id"], _solvent(experiment))
                if isotope == "1H" and prediction.get("source_kind") != "literature-reference" else None)
    overrides = component.get("splitting_overrides", {})
    for peak in peaks:
        original_ppm = peak["ppm"]
        offset = 0.
        adjustment = component.get("alignment_override", {})
        if adjustment.get("prediction_id") == prediction["id"] and _finite(adjustment.get("offset_ppm")):
            offset += adjustment["offset_ppm"]
        adjustment = component.get("peak_shift_overrides", {}).get(str(peak["marker_index"]), {})
        if adjustment.get("prediction_id") == prediction["id"] and _finite(adjustment.get("offset_ppm")):
            offset += adjustment["offset_ppm"]
        if offset:
            peak.update(ppm=original_ppm+offset, shift_ppm=original_ppm+offset,
                        original_predicted_ppm=original_ppm, display_offset_ppm=offset)
            if peak.get("uncertainty_window"):
                peak["uncertainty_window"] = [p+offset for p in peak["uncertainty_window"]]
        js, source = supplied_couplings(peak, bundle, isotope)
        native_pattern = pattern_for_peak(peak, coupling["bundle"]) if coupling else None
        if native_pattern is not None:
            js, source = native_pattern["couplings_hz"], "Mnova / Modgraph predicted J; first-order simulation"
            peak.update(coupling_prediction_id=coupling["id"], native_pattern=native_pattern["native_pattern"],
                        coupling_status="predicted", couplings_hz=js, splitting_source=source)
        if js and _finite(frequency) and frequency > 0:
            peak.update(lines_ppm=split_lines(peak["ppm"], js, frequency), couplings_hz=js,
                        splitting_source=source)
        override = overrides.get(str(peak["marker_index"]), {})
        if override.get("prediction_id") == prediction["id"]:
            js = override.get("couplings_hz", [])
            peak["lines_ppm"] = split_lines(peak["ppm"], js, frequency)
            peak["couplings_hz"] = js
            peak["splitting_source"] = "User-supplied J values; first-order spin-1/2 approximation"
    profile = _profile(axis, peaks, isotope, frequency)
    height = float(np.max(np.abs(data)))
    warnings = ["Display linewidth: 1 Hz when frequency is known. Relative heights are illustrative.",
                "Splitting uses supplied J values only (first-order approximation); unsplit centers have no J data."]
    if coupling:
        warnings[1] = "Mnova / Modgraph predicted J values; first-order splitting. Strong coupling and exchange are not simulated."
        warnings.extend(coupling["bundle"].get("warnings", []))
        if not _finite(frequency) or frequency <= 0:
            warnings.append("Set the experimental spectrometer frequency to render J splitting.")
    raw = bundle.get("raw_response", {})
    csp5_specific = raw.get("csp5", {}).get("solvent_specific")   # CSP5 solvent models cover protons only
    if (csp5_specific is False or csp5_specific and isotope != "1H"
            or raw.get("nmrnet", {}).get("solvent_correction") is False):
        warnings.append("Requested solvent matches; this model does not apply a solvent-specific correction.")
    source_kind = prediction.get("source_kind", "model-prediction")
    result.update(source_kind=source_kind, source_id=prediction["id"],
                  label="Published shift regions" if source_kind == "literature-reference" else
                        "Predicted · " + str(prediction.get("provider") or bundle.get("provider") or "model"),
                  provider=prediction.get("provider") or bundle.get("provider"),
                  x=axis.copy(), y=profile * height, peaks=peaks,
                  normalization=height, warnings=warnings, solvent=_solvent(experiment))
    result.update(source="prediction", source_label=result["label"], label=result["name"])
    if coupling:
        result.update(coupling_prediction_id=coupling["id"], coupling_provider=coupling["provider"])
        result["source_label"] += " · J: Mnova / Modgraph"
    return result


def build_components(store, experiment_id: str, state: dict | None = None, *, x=None, y=None) -> list[dict]:
    """Resolve all saved compounds; one that cannot be drawn stays visible with its warning."""
    state = state or load_state(store, experiment_id)
    result = []
    for index, component in enumerate(state.get("components", [])):
        item = dict(component)
        item.setdefault("color", COLORS[index % len(COLORS)])
        try:
            result.append(build_component(store, experiment_id, item, x=x, y=y, state=state))
        except (ValueError, KeyError) as error:
            candidate = store.get("candidate", item["candidate_id"])
            _, axis, data = _target_arrays(store, experiment_id, x, y)
            result.append(dict(item, name=candidate.get("name", "Compound"), x=axis.copy(),
                               y=np.zeros_like(data), peaks=[], source_kind="unavailable",
                               label="Needs review", warnings=[str(error)]))
    return result
