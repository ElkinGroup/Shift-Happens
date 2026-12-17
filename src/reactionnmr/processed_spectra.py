"""Persist reversible display processing separately from acquired snapshots."""
from __future__ import annotations

from copy import deepcopy

from .comparison import load_state, save_state
from .models import input_hash, timestamp
from .processing import (
    METHOD, process_1d, align_to_selected_peak, needs_solvent_choice, normalize_solvent, reference_crosspeak, rephase,
    solvent_metadata_status,
)


def processing_inputs(store, experiment_id):
    experiment = store.get("experiment", experiment_id)
    state = load_state(store, experiment_id)
    options = dict(state.get("processing", {}))
    options.setdefault("baseline", True)
    options.setdefault("alignment", True)
    solvent = ((options.get("solvent_override") if options.get("solvent_confirmed") else None)
               or experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
    if experiment.get("dimension") == 2:   # a map's scale follows the tube's 1D spectra: a move of theirs is a new processing
        options["tube_offsets"] = tube_offsets(store, experiment)
    key = input_hash({"method": METHOD, "experiment": experiment_id, "data": experiment["data_hash"],
                      "axis": experiment["axes"][0]["values_hash"], "options": options})
    return experiment, options, normalize_solvent(solvent), key


def _saved(store, experiment, options) -> tuple[dict | None, bool]:
    """The spectrum's saved processing made by this method from its acquired arrays with these options (the newest
    such, or None), and whether it has any saved processing at all.

    Matched on what the processing record says of itself, none of which names a file: an export rewrites every path
    in the spectrum's own record, and the importing computer still has to find the processing that came with it."""
    saved = store.list("spectrum-processing", experiment_id=experiment["id"])
    for record in reversed(saved):
        provenance = record.get("provenance") or {}
        if (provenance.get("method") == METHOD and provenance.get("user_options") == options
                and record.get("source_data_hash") == experiment["data_hash"]
                and record.get("source_axis_hash") == experiment["axes"][0]["values_hash"]):
            return record, True
    return None, bool(saved)


def current_processing(store, experiment_id):
    experiment, options, solvent, key = processing_inputs(store, experiment_id)
    found, processed_before = _saved(store, experiment, options)
    if found:
        return found
    if experiment.get("dimension") == 2 and processed_before:
        # the tube's 1D spectra moved since (the knowns re-reference them after the maps are made): it follows their
        # saved processing now, whatever moved them, so a reader never gets a stale or missing map
        return _process_map(store, experiment, options, solvent, key)
    return None


def ensure_processing(store, experiment_id):
    if store.get("experiment", experiment_id).get("dimension") == 2:   # its scale is the tube's 1D spectra's: those first
        tube_offsets(store, store.get("experiment", experiment_id), ensure=True)
    experiment, options, solvent, key = processing_inputs(store, experiment_id)
    found, _processed_before = _saved(store, experiment, options)
    if found:
        return found
    if experiment.get("dimension") == 2:
        return _process_map(store, experiment, options, solvent, key)
    x = store.read_array(experiment["axes"][0]["values_hash"])
    y = store.read_array(experiment["data_hash"])
    if options.get("phase_degrees") and experiment.get("imaginary_hash"):   # the chemist's correction to the automatic phase
        y = rephase(y, store.read_array(experiment["imaginary_hash"]), *options["phase_degrees"])
    metadata = dict(experiment.get("metadata", {}), name=experiment.get("name", ""),
                    frequency_mhz=experiment["axes"][0].get("frequency_mhz"))
    original_metadata = deepcopy(metadata)
    if options.get("solvent_confirmed"):
        # Keep the conflicting source information in provenance. A confirmed
        # override is a user decision rather than a guess from a filename.
        for field in ("name", "title", "source_name"):
            metadata.pop(field, None)
    manual = options.get("manual_peak_ppm")
    result = process_1d(x, y, solvent, experiment["isotopes"][0], metadata=metadata,
                        baseline=bool(options["baseline"]),
                        alignment=bool(options["alignment"] and manual is None))
    provenance = deepcopy(result.provenance)
    out_x, out_y, status, offset = result.x, result.y, result.alignment_status, result.alignment_ppm
    warnings = list(result.warnings)
    if manual is not None and options.get("alignment"):
        if result.alignment_status == "conflict" and not options.get("solvent_confirmed"):
            raise ValueError("Confirm the NMR solvent before selecting a reference peak.")
        if experiment["isotopes"][0] != "1H":
            raise ValueError("Reviewed residual-solvent alignment currently supports proton spectra.")
        aligned = align_to_selected_peak(x, result.y, float(manual), solvent, reviewed=True)
        out_x, status, offset = aligned.x, aligned.alignment_status, aligned.alignment_ppm
        provenance["alignment"] = aligned.provenance["alignment"]
        provenance["processed_axis_hash"] = aligned.provenance["processed_axis_hash"]
    moved = options.get("solvent_shift")
    if moved:   # re-referenced after the comparison found every compound's signals off by the same amount
        out_x = out_x + moved["ppm"][0]
        offset = (offset or 0.) + moved["ppm"][0]
        warnings.append(moved["reason"])
    provenance.update(source_metadata=original_metadata, user_options=options,
                      acquisition_snapshot_hash=experiment.get("snapshot_hash"))
    import sqlite3
    record = {
        "id": "processing-" + key, "experiment_id": experiment_id, "input_hash": key,
        "source_data_hash": experiment["data_hash"], "source_axis_hash": experiment["axes"][0]["values_hash"],
        "data_hash": store.write_array(out_y), "axis_hash": store.write_array(out_x),
        "baseline_hash": store.write_array(result.baseline), "baseline_enabled": bool(options["baseline"]),
        "alignment_status": status, "alignment_ppm": offset, "solvent": solvent,
        "warnings": warnings, "provenance": provenance, "created_at": timestamp(),
        "authoritative": False, "screening_only": True,
    }
    try:
        with store.transaction():
            return store.put("spectrum-processing", record)
    except sqlite3.OperationalError:
        return record


def _process_map(store, experiment, options, solvent, key):
    if _tube_referenced(experiment):
        return _reference_tube(store, experiment, options, solvent, key)
    return _reference_hc(store, experiment, options, solvent, key)


def _tube_referenced(experiment) -> bool:
    """An HMBC, a COSY or a 1H-15N map: no solvent cross-peak of its own to reference on, so it takes the tube's offsets
    (``tube_offsets``); a 15N axis keeps the file's scale, as no 1D 15N spectrum is read."""
    from .multispectral import hc_kind
    isotopes = list(experiment.get("isotopes") or [])
    return experiment.get("dimension") == 2 and (isotopes in (["1H", "1H"], ["1H", "15N"]) or
                                                 sorted(isotopes) == ["13C", "1H"] and hc_kind(experiment) not in ("HSQC", "HMQC"))


def tube_offsets(store, experiment, ensure=False) -> dict:
    """One offset per nucleus for the whole tube, ``{isotope: ppm}``: what referencing moved the tube's 1D 1H spectrum by
    (on the residual solvent, then on the knowns: ``screening_workflow.re_reference``), and its 1D 13C spectrum (on the
    solvent's C-D multiplet). The spectra of one tube are acquired on one lock, so their raw scales agree (on the audited
    tubes the hand analysis read +0.052 / +0.083 ppm in the 1D spectra and +0.050 / +0.06 in the HSQC). An HSQC's carbon
    offset is not carried over: it may hold a move read off the predictions themselves (``common_offsets``), which on
    another map would only repeat them; without a 1D 13C spectrum a carbon axis keeps the file's scale. Reading
    (``current_processing``) uses the 1D spectra's processing as saved; ``ensure`` makes it first."""
    found = {}
    for other in store.list("experiment"):
        if other["id"] == experiment["id"] or other.get("sample_id") != experiment.get("sample_id") or other.get("role", "target") != experiment.get("role", "target"):
            continue
        if other.get("dimension") == 1 and other.get("isotopes") in (["1H"], ["13C"]) and other["isotopes"][0] not in found:
            processed = ensure_processing(store, other["id"]) if ensure else current_processing(store, other["id"])
            if processed:
                found[other["isotopes"][0]] = float(processed.get("alignment_ppm") or 0.)
    return found


def _reference_tube(store, experiment, options, solvent, key):
    """An HMBC's or a COSY's axes moved by the tube's offsets (``tube_offsets``), each axis by its nucleus's."""
    offsets = options.get("tube_offsets") or {}
    isotopes = list(experiment["isotopes"])
    moves = [offsets.get(isotope, 0.) for isotope in isotopes]
    hashes = [store.write_array(store.read_array(axis["values_hash"]) + move) for axis, move in zip(experiment["axes"], moves)]
    missing = [isotope for isotope in dict.fromkeys(isotopes) if isotope not in offsets]
    warnings = ([f"No 1D {', '.join(missing)} spectrum of this tube to take the reference from; the file's own scale is used for it."]
                if missing else [])
    import sqlite3
    record = {
        "id": "processing-" + key, "experiment_id": experiment["id"], "input_hash": key,
        "source_data_hash": experiment["data_hash"], "source_axis_hash": experiment["axes"][0]["values_hash"],
        "data_hash": experiment["data_hash"], "axis_hash": hashes[0], "axis_hashes": hashes, "baseline_enabled": False,
        "alignment_status": "unavailable" if missing else "aligned", "alignment_ppm": moves[0], "tube_offsets_ppm": moves,
        "solvent": solvent, "warnings": warnings,
        "provenance": {"method": METHOD, "alignment": {"status": "tube", "offsets_ppm": offsets}, "user_options": options,
                       "originals_unchanged": True, "acquisition_snapshot_hash": experiment.get("snapshot_hash")},
        "created_at": timestamp(), "authoritative": False, "screening_only": True,
    }
    try:
        with store.transaction():
            return store.put("spectrum-processing", record)
    except sqlite3.OperationalError:
        return record


def _reference_hc(store, experiment, options, solvent, key):
    """Reference an HSQC or HMQC: its 1H axis by the tube's 1D 1H spectrum, as an HMBC's (one lock; the 1D's line is
    sharper than a cross-peak, and the knowns move the 1D once more after the map is made: a thioether crude's HSQC read
    0.040 ppm below its 1D otherwise), its 13C axis on its residual-solvent cross-peak, or without one on the tube's 1D
    13C spectrum (its carbons and the 13C spectrum's read 0.2 ppm apart otherwise). Without a 1D 1H spectrum the 1H axis
    takes the cross-peak too. Other 2D spectra have no saved processing."""
    from .multispectral import hc_kind
    if hc_kind(experiment) not in ("HSQC", "HMQC") or experiment["isotopes"] != ["1H", "13C"]:
        return None
    proton, carbon = (store.read_array(axis["values_hash"]) for axis in experiment["axes"])
    metadata = dict(experiment.get("metadata", {}), name=experiment.get("name", ""))
    if not options["alignment"]:
        detected = {"status": "disabled"}
    elif not options.get("solvent_confirmed") and solvent_metadata_status(solvent, metadata)["status"] == "conflict":
        detected = {"status": "unavailable", "warning": "The solvent in the name and in the record differ; confirm the "
                    "solvent before the spectrum is referenced to it."}
    else:
        detected = reference_crosspeak(proton, carbon, store.read_array(experiment["data_hash"]), solvent)
    tube = (options.get("tube_offsets") or {}) if options["alignment"] else {}
    own = detected.get("offset_ppm") if detected["status"] == "aligned" else None
    offsets = [tube.get("1H", own[0] if own else 0.), own[1] if own else tube.get("13C", 0.)]
    if "1H" in tube:
        detected = dict(detected, proton_by="tube")
    if not own and tube:   # no solvent cross-peak of its own (t1 ridges of strong aromatic lines stand in the box)
        detected = dict(detected, status="aligned", by="tube",
                        warning=" ".join(filter(None, [detected.get("warning"), "The tube's 1D offsets were used."])))
    moved = options.get("solvent_shift")
    if moved:   # re-referenced after the comparison found every compound's signals off by the same amount
        offsets = [offset + shift for offset, shift in zip(offsets, moved["ppm"])]
        detected = dict(detected, warning=" ".join(filter(None, [detected.get("warning"), moved["reason"]])))
    import sqlite3
    record = {
        "id": "processing-" + key, "experiment_id": experiment["id"], "input_hash": key,
        "source_data_hash": experiment["data_hash"], "source_axis_hash": experiment["axes"][0]["values_hash"],
        "data_hash": experiment["data_hash"], "axis_hash": store.write_array(proton + offsets[0]),
        "carbon_axis_hash": store.write_array(carbon + offsets[1]), "baseline_enabled": False,
        "alignment_status": detected["status"], "alignment_ppm": offsets[0], "carbon_alignment_ppm": offsets[1],
        "solvent": solvent, "warnings": [detected["warning"]] if detected.get("warning") else [],
        "provenance": {"method": METHOD, "alignment": detected, "user_options": options, "originals_unchanged": True,
                       "acquisition_snapshot_hash": experiment.get("snapshot_hash")},
        "created_at": timestamp(), "authoritative": False, "screening_only": True,
    }
    try:
        with store.transaction():
            return store.put("spectrum-processing", record)
    except sqlite3.OperationalError:
        return record


def _waits_for_solvent_peak(experiment, processed) -> bool:
    return (experiment["isotopes"] == ["1H"] and processed["alignment_status"] == "review"
            and needs_solvent_choice(processed.get("provenance", {}).get("alignment", {})))


def solvent_peak_choices(store, experiment_id) -> list[dict]:
    """The peaks to offer when a 1H spectrum waits for its residual-solvent peak, nearest the literature shift first.

    Each is ``{"ppm", "lines", "snr", "offset_ppm"}``: the peak's position on the acquired scale, its number of
    lines, its height over the noise, and the shift the axis would get. Empty when the spectrum is not waiting.
    """
    processed = ensure_processing(store, experiment_id)
    if not _waits_for_solvent_peak(store.get("experiment", experiment_id), processed):
        return []
    detection = processed["provenance"]["alignment"]
    return sorted(({"ppm": peak["center_ppm"], "lines": peak["line_count"], "snr": peak["snr"],
                    "offset_ppm": detection["expected_ppm"] - peak["center_ppm"]} for peak in detection["candidates"]),
                  key=lambda peak: abs(peak["offset_ppm"]))


def choose_solvent_peak(store, experiment_id, ppm: float | None) -> dict:
    """Record the user's answer for a waiting spectrum and return its new processing.

    ``ppm`` is the acquired position of the residual-solvent peak. ``None`` means it is none of the peaks
    offered: the spectrum is then used on the file's own scale, by the user's decision.
    """
    state = load_state(store, experiment_id)
    state["processing"] = dict(state.get("processing", {}), manual_peak_ppm=None if ppm is None else float(ppm),
                               alignment=ppm is not None, solvent_shift=None)   # the chemist's reference replaces the app's re-referencing
    save_state(store, experiment_id, state)
    return ensure_processing(store, experiment_id)


def shift_reference(store, experiment_id, ppm, reason) -> dict:
    """Move a 1D spectrum's or an HSQC's scale by ``ppm`` (one value per axis, added to every position) on top of its
    referencing, with ``reason`` among its warnings, and return its new processing. ``ppm`` None takes the move off.
    Kept in the experiment's processing state, so the spectrum on screen, the comparison and the chemist's
    assignments all use the moved scale."""
    state = load_state(store, experiment_id)
    state["processing"] = dict(state.get("processing", {}),
                               solvent_shift=None if ppm is None else {"ppm": [float(value) for value in ppm], "reason": reason})
    save_state(store, experiment_id, state)
    return ensure_processing(store, experiment_id)   # the tube's maps follow when read (``current_processing``)


def effective_experiment(store, experiment, *, processing=None):
    """A view/screen snapshot; original arrays and sample eligibility are retained."""
    processed = processing or current_processing(store, experiment["id"])
    if not processed:
        return deepcopy(experiment)
    value = deepcopy(experiment)
    value["data_hash"] = processed["data_hash"]
    value["axes"][0]["values_hash"] = processed["axis_hash"]
    if processed.get("carbon_axis_hash"):   # an HSQC or HMQC: both axes are referenced
        value["axes"][1]["values_hash"] = processed["carbon_axis_hash"]
    for axis, values_hash in zip(value["axes"], processed.get("axis_hashes") or []):   # an HMBC or COSY: the tube's offsets
        axis["values_hash"] = values_hash
    for axis in value["axes"]:
        values = store.read_array(axis["values_hash"])
        axis["window"] = [float(values.min()), float(values.max())]
    value["solvent"] = processed["solvent"]
    value["processing_id"] = processed["id"]
    value["processing_warnings"] = processed["warnings"]
    aligned = processed["alignment_status"] in ("aligned", "reviewed")
    if aligned:
        anchor = (processed.get("provenance") or {}).get("alignment", {}).get("anchor")
        signal = "TMS" if anchor == "TMS" else f"{'Residual solvent' if experiment['isotopes'][0] == '1H' else 'Solvent signal'} ({processed['solvent']})"
        for axis in value["axes"]:
            axis["reference_convention"] = signal
    same_sample = value.get("sample_relation", "same_sample") == "same_sample"
    existing_reference = bool(experiment["axes"][0].get("reference_convention"))
    if processed["alignment_status"] == "conflict":
        value["eligibility"] = "annotation_only"
        value["eligibility_reason"] = "Confirm conflicting solvent metadata before ranking"
    elif _waits_for_solvent_peak(experiment, processed):
        value["eligibility"] = "annotation_only"
        value["eligibility_reason"] = "Pick the residual-solvent peak before this spectrum is ranked"
    elif same_sample and (aligned or existing_reference):
        value["eligibility"] = "scoring"
        value["eligibility_reason"] = ""
    elif same_sample:
        value["eligibility_reason"] = "Reference needs review. " + " ".join(processed.get("warnings", []))
    return value
