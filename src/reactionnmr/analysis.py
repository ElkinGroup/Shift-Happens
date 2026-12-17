"""Application use cases. SQLite owns state and artifacts own immutable numerical data."""

from __future__ import annotations

import csv
import json
import threading
from pathlib import Path

import numpy as np

from .models import (BridgeError, EXPERIMENT_AXES, input_hash, new_id, timestamp,
                     validate_features)
from .store import Store


class AnalysisController:
    def __init__(self, store: Store):
        self.store = store
        self.lock = threading.RLock()
        analyses = store.list("analysis")
        if not analyses:
            store.put("analysis", {"id": new_id(), "title": store.path.stem if hasattr(store, "path")
                                   else "Reaction mixture", "sample_id": "sample-1",
                                   "sample_state": "unspecified", "created_at": timestamp(),
                                   "candidate_revision": 0, "spectrum_revision": 0,
                                   "report_revision": 0})
        self.analysis_id = store.list("analysis")[0]["id"]
        self._fill_snr()

    def _fill_snr(self):
        """Give the runs kept before S/N was recorded their ions' S/N, from their kept traces (``lcms.fill_snr``), once."""
        from .lcms import fill_snr
        from .providers import load_settings

        records = [("settings", load_settings(self.store))] + [("lcms-run", run) for run in self.store.list("lcms-run")]
        for kind, record in records:
            peaks = record.get("lcms_peaks") or []
            if not record.get("lcms_traces") or all("all_snr" in peak for peak in peaks if peak.get("all_ions")):
                continue
            try:
                filled = fill_snr(peaks, self.store.read_artifact(record["lcms_traces"]))
            except (OSError, KeyError, ValueError):   # a missing or unreadable traces file: the run keeps what it has
                continue
            with self.lock, self.store.transaction():
                self.store.put(kind, dict(record, lcms_peaks=filled))

    @property
    def analysis(self) -> dict:
        return self.store.get("analysis", self.analysis_id)

    def change(self, reason: str, *, candidates=False, spectra=False, store: Store | None = None):
        """Record a change; ``store``: another connection to the same project whose transaction it joins (a worker's)."""
        store = store or self.store
        with self.lock, store.transaction():
            revision = store.bump_revision(reason)
            analysis = store.get("analysis", self.analysis_id)
            analysis["report_revision"] = revision
            if candidates:
                analysis["candidate_revision"] += 1
            if spectra:
                analysis["spectrum_revision"] += 1
            store.put("analysis", analysis)
            return revision

    def add_structure(self, text: str, name="", format="smiles", source="manual") -> dict:
        from .adapters.structures import normalize_structure

        normalized = normalize_structure(text, format=format)
        return self.add_normalized_structure(normalized, name=name, source=source)

    def add_normalized_structure(self, normalized, name="", source="manual") -> dict:
        from .adapters.structures import map_structure

        molecule = normalized.to_dict()
        with self.lock, self.store.transaction():
            existing = self.store.list("molecule", identity_key=molecule["identity_key"])
            if existing:
                molecule = existing[0]
                try:
                    mapping = map_structure(normalized, molecule["molblock"])
                except ValueError as error:   # the drawing's atom numbers are only a record; the compound still counts
                    mapping = {"ambiguous": True, "source_atom_id": {}, "unavailable": str(error)}
                self.store.put("structure-source", {"molecule_id": molecule["id"],
                    "source": source, "source_graph": normalized.to_dict(), "assignment_map": mapping,
                    "source_document_hash": self.store.write_artifact(
                        normalized.source_text.encode("utf-8"), ".txt")})
                candidates = self.store.list("candidate", molecule_id=molecule["id"])
                if candidates:
                    candidate = candidates[0]
                    candidate["sources"] = sorted(set(candidate.get("sources", []) + [source]))
                    self.store.put("candidate", candidate)
                    self.change("Additional candidate source", candidates=True)
                    return candidate
            else:
                molecule = self.store.put("molecule", molecule)
                self.store.put("structure-source", {"molecule_id": molecule["id"], "source": source,
                    "source_graph": normalized.to_dict(),
                    "assignment_map": {"ambiguous": False, "source_atom_id": normalized.atom_map},
                    "source_document_hash": self.store.write_artifact(
                        normalized.source_text.encode("utf-8"), ".txt")})
            candidate = self.store.put("candidate", {
                "id": new_id(), "molecule_id": molecule["id"],
                "name": name.strip() or f"Candidate {len(self.store.list('candidate')) + 1}",
                "smiles": molecule.get("canonical_smiles", molecule.get("smiles", "")),
                "source": source, "sources": [source], "included": True,
                "status": "Needs prediction or authentic-reference evidence",
                "created_at": timestamp(),
            })
            self.change("Candidate added", candidates=True)
            return self.store.get("candidate", candidate["id"])

    def add_experiment(self, payload: dict, allow_related=False, once=False) -> dict:
        """Input arrays become immutable artifacts; a spectrum/feature snapshot is indivisible.

        With ``once`` (a file being imported) a spectrum whose kind, intensities and ppm axes equal one already in
        the same sample is not added again: that one is returned, marked ``duplicate`` (not stored). Without it an
        identical acquisition is added and the comparison shows it as a duplicate."""
        return self._keep_experiment(self._checked_experiment(payload), allow_related, once)

    def _checked_experiment(self, payload: dict) -> dict:
        """A spectrum checked and its arrays written, ready for ``_keep_experiment``. No lock is held here: writing a
        spectrum's arrays is the slow part of an import, and under the store's lock every read from the window's
        thread waited for it (a click during an upload of five spectra waited 0.56 s; 2.3 to 3.2 s with 0.4 s added
        to each write, as a slow or synced disk adds). An artifact is named by its content, so one written for a
        spectrum that is then refused or already held is only a file no record points to."""
        payload = dict(payload)
        kind = payload.get("kind")
        if kind not in EXPERIMENT_AXES:
            raise BridgeError("Choose a supported experiment type, such as 1H or HSQC.")
        axes = payload.get("axes", [])
        nuclei = EXPERIMENT_AXES[kind]
        if len(axes) != len(nuclei):
            raise BridgeError("One explicitly labeled axis is required per experiment dimension.")
        dimension = len(axes)
        axis_arrays, axis_records = [], []
        for axis, isotope in zip(axes, nuclei):
            if axis.get("isotope") != isotope:
                raise BridgeError(f"{kind} expects the {isotope} axis in the declared orientation.")
            values = np.asarray(axis.get("values", []), dtype=np.float64)
            if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
                raise BridgeError("Each axis requires at least two finite ppm coordinates.")
            delta = np.diff(values)
            if not (np.all(delta > 0) or np.all(delta < 0)):
                raise BridgeError("A ppm axis must be strictly monotonic.")
            frequency = axis.get("frequency_mhz")
            if frequency is not None and (not np.isfinite(frequency) or frequency <= 0):
                raise BridgeError("Observation frequencies must be positive MHz values.")
            axis_arrays.append(values)
            record = {k: v for k, v in axis.items() if k != "values"}
            record["window"] = [float(values.min()), float(values.max())]
            record["direction"] = "ascending" if delta[0] > 0 else "descending"
            record["offset_ppm"] = float(record.get("offset_ppm", 0))
            axis_records.append(record)
        data = np.asarray(payload.get("data", []), dtype=np.float64)
        imaginary = payload.pop("imaginary", None)   # of a spectrum transformed here, kept so its phase can be adjusted
        if imaginary is not None:
            imaginary = np.asarray(imaginary, dtype=np.float64)
            if dimension != 1 or imaginary.shape != data.shape or not np.all(np.isfinite(imaginary)):
                raise BridgeError("The imaginary part must be finite and match a 1D spectrum point for point.")
        shape = (len(axis_arrays[0]),) if dimension == 1 else (
            len(axis_arrays[1]), len(axis_arrays[0]))
        if data.shape != shape or not np.all(np.isfinite(data)):
            raise BridgeError(f"Data must be finite with shape {shape}; 2D rows are the Y axis.")
        features = validate_features(payload.get("features", []), dimension)
        feature_kind = payload.get("feature_kind", "crosspeaks" if dimension == 2 else "line_peaks")
        if feature_kind not in ("crosspeaks", "line_peaks", "resonance_centers"):
            raise BridgeError("Feature representation must be explicitly named.")
        if (feature_kind == "crosspeaks") != (dimension == 2):
            raise BridgeError("Crosspeak features require a two-dimensional experiment.")
        data_hash = self.store.write_array(data)
        for record, array in zip(axis_records, axis_arrays):
            record["values_hash"] = self.store.write_array(array)
        if imaginary is not None:
            payload["imaginary_hash"] = self.store.write_array(imaginary)
        native_json = payload.pop("native_json", None)
        if native_json is not None:
            encoded = native_json.encode("utf-8") if isinstance(native_json, str) else json.dumps(
                native_json, allow_nan=False).encode("utf-8")
            payload["source_document_hash"] = self.store.write_artifact(encoded, ".json")
        referenced = all(a.get("reference_convention") for a in axes)
        return {"payload": payload, "kind": kind, "dimension": dimension, "nuclei": nuclei, "axes": axis_records,
                "data_hash": data_hash, "features": features, "feature_kind": feature_kind, "referenced": referenced}

    def _keep_experiment(self, ready: dict, allow_related=False, once=False) -> dict:
        """The record of a spectrum from ``_checked_experiment``, in one transaction."""
        payload, kind, data_hash = ready["payload"], ready["kind"], ready["data_hash"]
        with self.lock, self.store.transaction():
            analysis = self.analysis
            sample_id = payload.get("sample_id", analysis["sample_id"])
            sample_state = payload.get("sample_state", analysis["sample_state"])
            relation = "same_sample"
            if sample_id != analysis["sample_id"] or sample_state != analysis["sample_state"]:
                if not allow_related:
                    raise BridgeError("This spectrum has a different sample or preparation state. "
                                      "Import it as a related aliquot for annotation only.")
                relation = "related_aliquot"
            values = [axis["values_hash"] for axis in ready["axes"]]
            same = next((record for record in self.store.list("experiment", data_hash=data_hash)
                         if record.get("role") == "target" and record["kind"] == kind
                         and record.get("sample_id", analysis["sample_id"]) == sample_id
                         and [axis.get("values_hash") for axis in record["axes"]] == values), None)
            if once and same is not None:
                return dict(same, duplicate=True)
            experiment = {k: v for k, v in payload.items() if k not in ("data", "axes", "id")}
            experiment.update({"id": new_id(), "kind": kind, "dimension": ready["dimension"],
                               "isotopes": ready["nuclei"], "axes": ready["axes"], "data_hash": data_hash,
                               "features": ready["features"], "feature_kind": ready["feature_kind"],
                               "role": "target", "sample_id": sample_id, "sample_state": sample_state,
                               "sample_relation": relation, "created_at": timestamp()})
            experiment["eligibility"] = (
                "scoring" if relation == "same_sample" and ready["referenced"] else "annotation_only")
            experiment["eligibility_reason"] = ("" if experiment["eligibility"] == "scoring" else
                "Related aliquot or reference convention has not been established")
            experiment["snapshot_hash"] = input_hash(experiment)
            saved = self.store.put("experiment", experiment)
            self.change("Spectrum snapshot added", spectra=True)
            return saved

    def import_file(self, path: Path, metadata: dict | None = None, allow_related=False,
                    notes: list | None = None, sample_id: str | None = None) -> list[dict]:
        """Add the spectra in a file or Bruker folder; ``notes`` collects why any spectrum in a folder was left out.

        ``sample_id`` puts them in another sample of the same reaction (a timepoint) than the analysis's own.
        """
        from .adapters.archives import origin
        from .adapters.instrument_files import is_instrument_path, read_spectra
        if sample_id is not None:
            allow_related = True
        if is_instrument_path(path):
            spectra, skipped = read_spectra(path)
            if notes is not None:
                notes.extend(skipped)
            # Each spectrum remembers the file or folder it was read from: a reader's own, closer path before the one
            # given, and for one inside an unpacked archive the archive, never its temporary copy (``origin``).
            ready = [self._checked_experiment({**s, "source_path": str(origin(s.get("source_path") or path)),
                                               **({"sample_id": sample_id} if sample_id else {})}) for s in spectra]
            with self.lock, self.store.transaction():   # all of a file's spectra, or none
                return [self._keep_experiment(one, allow_related=allow_related, once=True) for one in ready]
        if path.stat().st_size > 256 * 1024 * 1024:
            raise BridgeError("Import exceeds the 256 MiB file limit. Use the native connector.")
        if path.suffix.lower() == ".csv":
            if not metadata:
                raise BridgeError("CSV import requires experiment and reference metadata.")
            rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines()))
            values = []
            for i, row in enumerate(rows):
                if not row or all(not c.strip() for c in row):
                    continue
                if len(row) != 2:
                    raise BridgeError("CSV needs exactly two columns: ppm and signed intensity.")
                try:
                    values.append([float(row[0]), float(row[1])])
                except ValueError:
                    if i == 0:
                        continue
                    raise BridgeError(f"CSV row {i + 1} contains a nonnumeric coordinate or intensity.")
            array = np.asarray(values)
            if array.ndim != 2 or len(array) < 2:
                raise BridgeError("CSV contains fewer than two numerical points.")
            payload = dict(metadata)
            payload["axes"] = [dict(metadata["axes"][0], values=array[:, 0].tolist())]
            payload["data"] = array[:, 1].tolist()
            payload["name"] = path.stem
            payload["source_name"], payload["source_path"] = path.name, str(path)
            return [self.add_experiment(payload, allow_related=allow_related, once=True)]
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict) and "experiments" in payload:
            experiments = payload["experiments"]
        else:
            experiments = [payload]
        if not isinstance(experiments, list):
            raise BridgeError("JSON experiments must be an array of snapshot records.")
        with self.lock, self.store.transaction():
            return [self.add_experiment(dict(e, source_path=str(origin(path)), **({"sample_id": sample_id} if sample_id else {})),
                                        allow_related=allow_related, once=True) for e in experiments]

    def import_scheme(self, path: Path | None = None, text: str | None = None, drawing: bytes | None = None) -> dict:
        """Add the reaction scheme, or the structures, in a ChemDraw, RXN, MOL, SDF or SMILES file, in pasted
        text, or in binary ChemDraw data copied to the clipboard.

        Returns ``{"reaction_id", "candidate_ids", "notes"}``: the reaction when the scheme has an arrow with a
        structure before it, the compounds made from structures drawn outside the reaction, and one sentence
        for each thing that was left out. A file that gives no structure raises ``BridgeError``.
        """
        from .adapters.scheme_files import read_scheme, scheme_from_drawing, scheme_from_text
        from .adapters.structures import normalize_structure

        scheme = (read_scheme(path) if path is not None else scheme_from_drawing(drawing) if drawing is not None
                  else scheme_from_text(text or ""))
        with self.lock, self.store.transaction():
            reaction_id = None
            if scheme["reactants"]:
                from .common_impurities import mark_solvents
                # A common solvent drawn over the arrow is shown as the reaction's solvent, not as an unreacted reagent.
                reaction = mark_solvents({**{role: list(scheme[role]) for role in ("reactants", "reagents", "products")},
                                          "reaction_solvent": scheme["solvent"]})
                # Roles read from a file are the drawer's, not yet looked at here; the review dialog can still change them.
                # ``unread``: inputs drawn with a structure RDKit cannot take, kept by name and formula, no structure
                reaction.update(conditions=scheme["conditions"], solvent=scheme["solvent"], unread=list(scheme.get("unread") or []),
                                reviewed=False, roles_reviewed=False, source=scheme["source_name"], created_at=timestamp())
                if scheme.get("original_cdxml"):
                    reaction["source_document_hash"] = self.store.write_artifact(
                        scheme["original_cdxml"].encode("utf-8"), ".cdxml")
                reaction_id = self.store.put("reaction", reaction)["id"]
                self.change("Reaction scheme added")
            names = scheme.get("names", {})   # a .smi file's names; other formats give none
            added = [self.add_normalized_structure(normalize_structure(smiles), name=names.get(smiles, ""),
                                                   source=scheme["source_name"])
                     for smiles in scheme["others"]]
        return {"reaction_id": reaction_id, "candidate_ids": [item["id"] for item in added], "notes": list(scheme["notes"])}

    def _pick_run(self, found: list[dict], sample_id: str | None, held: str) -> tuple[Path, str]:
        """Where one run is expected and ``held`` (a result set written for a sequence, an archive of runs) holds
        several (``chromatography.runs``), with nobody to ask (the window asks before it reads): the path of the one
        named like the timepoint or the experiment, or of the only sample among blanks and standards, and a sentence
        that says so. When neither tells, ``BridgeError`` names the runs; none is taken silently."""
        from .adapters.chromatography import run_choice, same_sample

        own = self.analysis["sample_id"]
        tube = next((record for record in self.store.list("tube") if record["sample_id"] == (sample_id or own)), {})
        names = [tube.get("name") or "", self.analysis.get("title") or ""]
        chosen, sure = run_choice(found, names)
        if not sure:
            named = ", ".join(f"{run['name']} in {run['path'].name}" for run in found[:4]) + ("…" if len(found) > 4 else "")
            raise BridgeError(f"{held} holds {len(found)} runs ({named}). Add the one you want by its own file or folder.")
        run = found[chosen[0]]
        why = ("it is named like this timepoint or experiment" if any(same_sample(run["name"], name) for name in names)
               else "it is the only one its sequence calls a sample")
        return run["path"], f"{held} holds {len(found)} runs; {run['name']} was added: {why}."

    def import_lcms(self, path: Path, sample_id: str | None = None) -> dict:
        """Read an LC-MS run and save its peaks, masses and traces: an Agilent OpenLab result set (``.rslt`` folder
        or its ``.dx`` file), a ChemStation ``.D`` folder, or an mzML file. Of a result set that holds a sequence
        the one injection ``_pick_run`` tells is read.

        Returns ``{"source", "peaks", "ions", "polarity", "notes"}``: the run's name, the number of peaks (0 for
        mzML, which is read as one summed spectrum) and of distinct masses saved, and the mode: "both" when the run
        labels every spectrum with its own, else "+" or "-" when it states one, which then also becomes the
        ``ms_polarity`` setting; otherwise None, and that setting is left as it is.

        With ``sample_id`` the run belongs to another sample of the reaction (a timepoint) than the analysis's own:
        it is kept as that sample's ``lcms-run`` record, replacing an earlier one, and the settings, whose masses
        are matched against the listed compounds, are left alone.
        """
        from .adapters.archives import origin
        from .adapters.chromatography import read_chromatography, runs
        from .lcms import interpret, main_peaks, pack, read_run, vendor_comparison
        from .providers import load_settings

        notes, saved, polarity = [], {}, None
        found = runs(path)
        if len(found) > 1:
            path, said = self._pick_run(found, sample_id, path.name)
            notes.append(said)
        try:
            if path.is_dir() or (path.suffix.lower() == ".dx" and path.is_file() and open(path, "rb").read(2) == b"PK"):
                loaded = {"kind": "run", "run": read_run(path)}
            else:
                loaded = read_chromatography(path)
        except BridgeError:
            raise
        except ValueError as error:
            raise BridgeError(f"{path.name} could not be read as a chromatography or mass-spectrometry run ({error}).") from error
        if loaded["kind"] == "run":
            run = loaded["run"]
            try:
                read = interpret(run)
            except BridgeError:
                raise
            except ValueError as error:
                raise BridgeError(f"{path.name} could not be read as a chromatography or mass-spectrometry run ({error}).") from error
            modes = {detector.get("polarity") for detector in run["detectors"] if detector["kind"] == "MS" and len(detector["labels"]) > 1}
            polarity = "both" if modes == {"+", "-"} else next(iter(modes)) if len(modes) == 1 else None
            observed = sorted({round(ion["mz"], 1) for peak in main_peaks(read["peaks"]) if not peak["zone"] for ion in peak["ions"]})
            saved = {"lcms_source": read["source"], "lcms_path": str(origin(path)), "lcms_trace": read["trace"], "lcms_peaks": read["peaks"],
                     "lcms_run": {"method": read["method"], "delay_min": read["delay_min"], "delay_from": read["delay_from"],
                                  "zones": read["zones"], "channels": read["channels"], "area_channel": read["area_channel"],
                                  "ripple": read["ripple"], "ms_signals": read["ms_signals"], "facts": run.get("metadata", {}),
                                  "vendor": vendor_comparison(run, read), "vendor_software": (run.get("vendor") or {}).get("software", "")}}
            if not read["ms_signals"]:
                notes.append(f"{path.name} has no full-scan MS signal, so no masses were read.")
            if read["selected_ion_signals"]:
                notes.append(f"Selected-ion signals in {path.name} ({', '.join(read['selected_ion_signals'])}) are not used.")
            if read["ms_signals"] and polarity is None:
                notes.append(f"{path.name} does not record its ion polarity; its masses are matched in the mode set under Observed masses.")
            if read["delay_from"] != "stated by the run's software" and read["ms_signals"] and read["channels"]:
                notes.append(f"The delay between the UV detector and the mass spectrometer ({60 * read['delay_min']:.1f} s) was estimated from the run.")
            traces = pack(run, read)
        else:
            read = loaded
            observed = [round(ion["mz"], 4) for ion in read["ions"]]
            polarity = read.get("polarity")
            notes.append(f"Mobile-phase and background ions are not removed from {path.name}; delete the ones you recognise.")
            traces = None
        if traces is not None:   # written before the lock is taken, as a spectrum's arrays are (``_checked_experiment``)
            saved["lcms_traces"] = self.store.write_artifact(traces, ".npz")
        if sample_id is not None:
            with self.lock, self.store.transaction():
                for earlier in self.store.list("lcms-run", sample_id=sample_id):
                    self.store.delete("lcms-run", earlier["id"])
                self.store.put("lcms-run", dict(saved, id=new_id(), sample_id=sample_id, lcms_source=read["source"],
                                                observed_mz=observed, ms_polarity=polarity, created_at=timestamp()))
                self.change("LC-MS run added to a timepoint")
            return {"source": read["source"], "peaks": len(read.get("peaks", ())), "ions": len(observed), "polarity": polarity,
                    "notes": notes}
        with self.lock, self.store.transaction():
            kept = {key: value for key, value in load_settings(self.store).items()
                    if key not in ("lcms_source", "lcms_path", "lcms_trace", "lcms_peaks", "lcms_run", "lcms_traces")}   # of a run read earlier
            if polarity in ("+", "-"):
                kept["ms_polarity"] = polarity
            self.store.put("settings", dict(kept, observed_mz=observed, **saved))
            self.change("Observed LC-MS masses updated")
        return {"source": read["source"], "peaks": len(read.get("peaks", ())), "ions": len(observed), "polarity": polarity,
                "notes": notes}

    def _solvent_groups(self, experiment_ids) -> dict:
        from .processing import normalize_solvent

        groups, names = {}, {}
        for experiment_id in experiment_ids:
            solvent = str(self.store.get("experiment", experiment_id).get("solvent") or "").strip()
            if solvent:
                key = normalize_solvent(solvent)
                groups.setdefault(names.setdefault(key, solvent), []).append(experiment_id)
        return groups

    def import_path(self, path: Path, sample_id: str | None = None) -> dict:
        """Add what a dropped or opened file or folder holds: a reaction scheme, spectra or an LC-MS run; an archive
        is unpacked for the reading (``_import_archive``).
        Spectra go to the analysis's own sample, or to the sample (timepoint) named by ``sample_id``.

        Returns ``{"experiment_ids", "reaction_id", "candidate_ids", "lcms", "notes", "solvents"}``; ``lcms`` is None or
        ``{"source", "peaks", "ions", "polarity"}``; ``solvents`` groups the added spectra by NMR solvent (``{solvent as
        the first file names it: [experiment ids]}``, spectra naming no solvent left out), and a note says so when there
        is more than one. A file this app does not read raises ``BridgeError`` with one sentence that names it and says
        what to add instead.
        """
        from .adapters.archives import is_archive
        from .adapters.instrument_files import is_instrument_path, is_lcms_path, unsupported_reason
        from .adapters.scheme_files import is_scheme_path

        if is_archive(path):
            return self._import_archive(path, sample_id)
        result = {"experiment_ids": [], "reaction_id": None, "candidate_ids": [], "lcms": None, "notes": [], "solvents": {}}
        if is_lcms_path(path):
            result["lcms"] = self.import_lcms(path, sample_id)
            result["notes"] = result["lcms"].pop("notes")
        elif is_scheme_path(path):
            result.update(self.import_scheme(path))
        elif is_instrument_path(path) or path.suffix.lower() == ".json":
            added = self.import_file(path, notes=result["notes"], sample_id=sample_id)
            result["experiment_ids"] = [item["id"] for item in added if not item.get("duplicate")]
            result["notes"] += [f"{path.name}: its {item['kind']} spectrum is already in this timepoint (read from "
                                f"{item.get('source_name') or item.get('name') or 'an earlier file'}), so it was not added again."
                                for item in added if item.get("duplicate")]
            result["solvents"] = self._solvent_groups(result["experiment_ids"])
            if len(result["solvents"]) > 1:
                counts = ", ".join(f"{solvent} ({len(ids)})" for solvent, ids in result["solvents"].items())
                result["notes"].append(f"{path.name} holds spectra in {len(result['solvents'])} NMR solvents: {counts}. Their "
                                       "shifts differ, so each solvent belongs in a timepoint of its own.")
        elif path.suffix.lower() == ".csv":
            raise BridgeError(f"{path.name} is a table of points without the experiment's details. Add it with Add spectrum > "
                              "Spectrum file, which asks for them.")
        else:
            raise BridgeError(unsupported_reason(path))
        return result

    def _import_archive(self, path: Path, sample_id: str | None) -> dict:
        """What an archive holds, as ``import_path`` adds it: its LC-MS run and its spectra, both when it holds both,
        read from a temporary copy that is removed afterwards (``archives.unpacked``). An archive of one file or one
        run folder is that file or folder. Of several runs the one ``_pick_run`` tells is added, or a note names them.
        The window sorts an archive itself before it reads (the start screen's ``sort_paths``), schemes included; this
        is the reading of one inside a batch bundle."""
        from .adapters.archives import unpacked
        from .adapters.chromatography import runs, runs_in
        from .adapters.instrument_files import is_lcms_path

        with unpacked(path) as folder:
            if folder.is_file() or is_lcms_path(folder):
                return self.import_path(folder, sample_id)
            result = {"experiment_ids": [], "reaction_id": None, "candidate_ids": [], "lcms": None, "notes": [], "solvents": {}}
            parts, refused = runs_in(folder), None
            found = [run for part in parts for run in runs(part)]
            try:
                run = parts[0] if parts else None
                if len(found) > 1:
                    run, said = self._pick_run(found, sample_id, path.name)
                    result["notes"].append(said)
                if run:
                    result["lcms"] = self.import_lcms(run, sample_id)
                    result["notes"] += result["lcms"].pop("notes")
            except BridgeError as error:   # the spectra beside a run that cannot be read are still added
                refused = error
            try:
                spectra = self.import_path(folder, sample_id)
            except BridgeError:
                if refused is not None:   # no spectrum either: the run's own sentence
                    raise refused from None
                if not parts:             # neither a run nor a spectrum: the readers' sentence
                    raise
            else:
                result.update({key: value for key, value in spectra.items() if key in ("experiment_ids", "solvents")},
                              notes=result["notes"] + [str(refused)] * bool(refused) + spectra["notes"])
        return result
