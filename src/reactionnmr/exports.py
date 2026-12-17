"""The data files of an analysis, for other programs: its records as JSON (the kinds in ``RECORD_KINDS``), one row
per compound as CSV, the structures as SDF and the spectra as NPZ, written from one coherent snapshot with explicit
missing states.

The report a chemist reads is the workbench's report page (``ui/workbench/report_document``); nothing here lays out
a page.
"""
from __future__ import annotations

from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import io
import json
import os
import re
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from .model_info import local_model_reference
from .sharing import _parts as _path_parts

RECORD_KINDS = (
    "analysis", "sample", "spectrum_set", "candidate", "molecule", "experiment",
    "prediction", "reference",
    "report", "job", "generation", "reaction", "peak-annotation", "experimental-splitting", "verdict-splitting",
    "structure-source", "prediction-request", "settings",
    "literature-reference", "spectral-screen", "tube", "tube-amounts", "next-experiments", "candidate-proposals", "comparison", "spectrum-processing", "coupling-prediction", "common-impurity-screen",
    "assignment", "picked-peak", "peaks-cleared", "consultation", "detailed-analysis", "lcms-run", "timepoint-screen", "open-masses", "spectrum-quality",
    "flask-balance", "lc-picked-peak",
)

_HOME_FOLDER = re.compile(r"(?:[A-Za-z]:[\\/]Users[\\/]|/mnt/[a-z]/Users/|/home/|/Users/)[^\\/\s\"'<>]+")


def _without_machine_paths(value: Any) -> Any:
    """A copy of what is exported with this computer's folders taken out.

    Saved predictions name every model file by its absolute path, which carries the user's account name and
    folder layout; an export is made to be handed on. A string that is a path (a drive's, a network share's or a
    POSIX one) keeps its file name; dictionary keys that are paths (model file -> checksum) keep the part below the
    folder they share, so they stay distinct; a home folder named inside a longer text becomes ``~``. The project
    itself is not changed.
    """
    if isinstance(value, dict):
        parts = {key: pieces for key in value if (pieces := _path_parts(key))}
        shared = len(os.path.commonprefix(list(parts.values()))) if parts else 0
        shared = min([shared] + [len(pieces) - 1 for pieces in parts.values()])   # always keep the file name
        return {("/".join(parts[key][shared:]) if key in parts else key): _without_machine_paths(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_machine_paths(item) for item in value]
    if isinstance(value, str):
        pieces = _path_parts(value)
        return pieces[-1] if pieces else _HOME_FOLDER.sub("~", value)
    return value


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)


def _csv_safe(value: Any) -> Any:
    # Quoting a cell does not prevent spreadsheet formula execution. Original
    # strings remain exact in JSON; only potentially executable CSV text is escaped.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


class _Snapshot:
    """Give the comparison the export's captured records and immutable array reader."""

    def __init__(self, records, read_array):
        self.records = records
        self.array_reader = read_array
        self.made = {}

    def write_array(self, array):
        """Keep an array the comparison makes on the way (a map's axes moved onto the tube's reference, when the 1D
        spectra moved after the map was last processed) in memory, under the name the project would give it."""
        import hashlib
        import io
        output = io.BytesIO()
        np.save(output, np.asarray(array), allow_pickle=False)
        digest = hashlib.sha256(output.getvalue()).hexdigest()
        self.made[digest] = np.asarray(array)
        return digest

    def put(self, kind, record):
        return record   # the project is not changed by an export

    def transaction(self):
        return nullcontext(self)

    reading = transaction

    def list(self, kind, **filters):
        return [record for record in self.records.get(kind, [])
                if all(record.get(key) == value for key, value in filters.items())]

    def last(self, kind, **filters):
        records = self.list(kind, **filters)
        return records[-1] if records else None

    def has(self, kind):
        return bool(self.records.get(kind))
    def newest(self, kind, **filters):
        return reversed(self.list(kind, **filters))

    def get(self, kind, record_id):
        records = self.list(kind, id=record_id)
        if not records:
            raise KeyError(f"Missing captured {kind} record")
        return records[0]

    def read_array(self, digest):
        if digest in self.made:
            return self.made[digest]
        value = self.array_reader(digest)
        if value is None:
            raise ValueError("An original spectrum array is unavailable")
        return value


def _molecule(candidate: dict[str, Any], molecules: dict[str, dict[str, Any]]) -> Any:
    from rdkit import Chem

    record = molecules.get(candidate.get("molecule_id"), {})
    if record.get("molblock"):
        mol = Chem.MolFromMolBlock(record["molblock"], removeHs=False)
        if mol is not None:
            return mol
    smiles = record.get("canonical_smiles") or record.get("smiles") or candidate.get("smiles")
    return Chem.MolFromSmiles(smiles) if smiles else None


def _atomic_write(path: Path, contents: bytes) -> None:
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".export-", delete=False) as output:
            temporary = output.name
            output.write(contents)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def export_data(store: Any, destination: str | Path | None = None) -> dict[str, Any]:
    """Write a coherent revision as CSV, JSON, SDF and full-resolution NPZ; returns their paths and the revision.

    This function belongs on a background worker. The SDF holds the valid molecular graphs; a structure that
    cannot be written is named in the JSON with its reason, never replaced by a made-up graph. The comparison in
    the files is the one saved for the snapshot's inputs, or one computed from the snapshot when none is saved;
    the project is not changed either way.
    """
    output_dir = Path(destination) if destination else Path(store.path) / "exports"
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Store's serialized transaction protects record coherence even when job
    # changes do not advance the scientific revision. Arrays are immutable.
    with store.transaction() if hasattr(store, "transaction") else nullcontext():
        revision = int(store.revision)
        records = {kind: store.list(kind) for kind in RECORD_KINDS}
    snapshot: dict[str, Any] = {
        "format": "reactionnmr-report-v1", "analysis_revision": revision,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "arrays_archive": f"report-revision-{revision:04d}.arrays.npz",
        "records": records, "artifact_errors": [], "structure_export_states": [],
    }
    arrays: dict[str, np.ndarray] = {}
    unavailable_arrays: set[str] = set()

    def read_array(digest: str | None) -> np.ndarray | None:
        if not digest or digest in unavailable_arrays:
            return None
        if digest not in arrays:
            try:
                arrays[digest] = store.read_array(digest)
            except (OSError, KeyError, ValueError, RuntimeError) as error:
                unavailable_arrays.add(digest)
                snapshot["artifact_errors"].append({"hash": digest, "state": "unavailable", "reason": str(error)})
                return None
        return arrays[digest]

    from .screening_workflow import capture_screen_inputs, compute_screen

    captured_reader = _Snapshot(records, read_array)
    captured_screen: dict[str, Any] = {"sources": {}}
    try:
        captured_screen = capture_screen_inputs(captured_reader)
        screening = compute_screen(captured_reader, captured_screen)
    except (KeyError, ValueError, TypeError, IndexError, RuntimeError) as error:
        screening = {
            "method": captured_screen.get("consumed_inputs", {}).get("method", "unavailable"),
            "input_hash": captured_screen.get("key", ""), "screening_only": True,
            "probability_calibrated": False,
            "consumed_inputs": captured_screen.get("consumed_inputs", {}), "scans": [],
            "results": [{"candidate_id": candidate["id"], "eligible": False,
                         "screening_score": None, "screening_rank": None,
                         "matches": [], "missing": [], "omitted": [],
                         "reason": "Screening unavailable: " + str(error)} for candidate in records["candidate"]],
        }
    snapshot["current_spectral_screen"] = screening
    screen_results = {result["candidate_id"]: result for result in screening.get("results", [])}

    for experiment in records["experiment"]:   # every spectrum goes into the archive, compared or not
        read_array(experiment.get("data_hash"))
        for axis in experiment.get("axes", []):
            read_array(axis.get("values_hash"))

    jobs = records["job"]
    molecules = {record["id"]: record for record in records["molecule"]}
    sdf_buffer = io.StringIO()
    try:
        from rdkit import Chem
        writer = Chem.SDWriter(sdf_buffer)
    except ImportError:
        writer = None
    for candidate in records["candidate"]:
        candidate_id = candidate["id"]
        if writer is None:
            snapshot["structure_export_states"].append({"candidate_id": candidate_id, "state": "unavailable", "reason": "RDKit is unavailable"})
            continue
        try:
            molecule = _molecule(candidate, molecules)
            if molecule is None:
                raise ValueError("No authoritative valid molecular graph is available")
            safe_title = str(candidate.get("name", candidate_id)).replace("\r", "\\r").replace("\n", "\\n").replace("$$$$", "\\$\\$\\$\\$")
            molecule.SetProp("_Name", safe_title)
            for key in ("id", "name", "source"):
                value = candidate.get(key)
                if value is not None:
                    # Single-line SDF fields cannot inject a new record terminator.
                    text = str(value).replace("\r", "\\r").replace("\n", "\\n").replace("$$$$", "\\$\\$\\$\\$")
                    molecule.SetProp("candidate_" + key, text)
            molecule.SetProp("analysis_revision", str(revision))
            writer.write(molecule)
            snapshot["structure_export_states"].append({"candidate_id": candidate_id, "state": "exported"})
        except (ValueError, RuntimeError) as error:
            snapshot["structure_export_states"].append({"candidate_id": candidate_id, "state": "unavailable", "reason": str(error)})
    if writer is not None:
        writer.flush()
        sdf_text = sdf_buffer.getvalue()
        writer.close()
    else:
        sdf_text = ""

    csv_buffer = io.StringIO(newline="")
    csv_writer = csv.DictWriter(csv_buffer, fieldnames=[
        "analysis_revision", "candidate_id", "name", "source", "candidate_status", "pending_jobs",
        "screening_eligible", "screening_score", "screening_rank", "screening_comparison_group",
        "support_level_out_of_10", "experimental_splitting_matches", "experimental_splitting_bonus_points",
        "hc_correlation_matches", "hc_correlation_bonus_points", "spectra_used", "spectra_considered",
        "screening_comparison_group_size", "screening_matched_group_count", "screening_total_group_count",
        "screening_distinctive_match_count", "screening_shared_match_count", "screening_missing_group_count",
        "screening_source_kind", "screening_method", "screening_reason", "screening_probability_calibrated",
        "mixture_fit_call", "mixture_fit_percent", "mixture_fit_low_percent", "mixture_fit_high_percent",
        "mixture_fit_carbons_found", "mixture_fit_carbons_required",
        "pattern_kind", "pattern_matched", "pattern_total", "pattern_score",
    ])
    csv_writer.writeheader()
    for candidate in records["candidate"]:
        candidate_id = candidate["id"]
        screen_result = screen_results.get(candidate_id, {})
        expected_source = captured_screen.get("sources", {}).get(candidate_id, {})
        candidate_jobs = [job for job in jobs if
                          job.get("candidate_id", job.get("inputs", {}).get("candidate_id")) == candidate_id
                          or candidate_id in job.get("inputs", {}).get("candidate_ids", [])]
        pending_jobs = [job for job in candidate_jobs if not job.get("superseded_by")
                        and job.get("state") not in {"completed", "failed", "cancelled"}]
        csv_record = {
            "analysis_revision": revision, "candidate_id": candidate_id, "name": candidate.get("name", ""),
            "source": candidate.get("source", ""), "candidate_status": candidate.get("status", "unassessed"),
            "pending_jobs": ";".join(str(job.get("state")) for job in pending_jobs),
            "screening_eligible": screen_result.get("eligible", False),
            "mixture_fit_call": screen_result.get("mixture_fit", {}).get("call", ""),
            **{"mixture_fit_" + label: (round(100 * screen_result["mixture_fit"][key], 1)
                                        if screen_result.get("mixture_fit") else "")
               for label, key in (("percent", "fraction"), ("low_percent", "low"), ("high_percent", "high"))},
            **{"pattern_" + key: screen_result.get("pattern", {}).get(key, "") for key in ("kind", "matched", "total", "score")},
            **{"mixture_fit_carbons_" + key: screen_result.get("mixture_fit", {}).get("carbon", {}).get(key, "")
               for key in ("found", "required")},
            "support_level_out_of_10": screen_result.get("support_level"),
            "experimental_splitting_matches": screen_result.get("splitting_support", {}).get("matched_count", 0),
            "experimental_splitting_bonus_points": screen_result.get("splitting_support", {}).get("bonus_points", 0),
            "hc_correlation_matches": sum(c["matched_count"] for c in screen_result.get("correlation_support", [])),
            "hc_correlation_bonus_points": screen_result.get("correlation_bonus_points", 0),
            "spectra_used": sum(c["status"] == "Used" for c in screen_result.get("spectrum_coverage", [])),
            "spectra_considered": len(screen_result.get("spectrum_coverage", [])),
            "screening_score": screen_result.get("screening_score"),
            "screening_rank": screen_result.get("screening_rank"),
            "screening_comparison_group": screen_result.get("comparison_group", ""),
            "screening_comparison_group_size": screen_result.get("comparison_group_size", ""),
            "screening_matched_group_count": screen_result.get("matched_group_count", ""),
            "screening_total_group_count": screen_result.get("total_group_count", ""),
            "screening_distinctive_match_count": screen_result.get("distinctive_match_count", ""),
            "screening_shared_match_count": screen_result.get("shared_match_count", ""),
            "screening_missing_group_count": screen_result.get("missing_group_count", ""),
            "screening_source_kind": expected_source.get("source_kind", "model-prediction") if expected_source else "unavailable",
            "screening_method": screening.get("method", "unavailable"),
            "screening_reason": screen_result.get("reason", ""),
            "screening_probability_calibrated": False,
        }
        csv_writer.writerow({key: _csv_safe(value) for key, value in csv_record.items()})
    report_revision = records["analysis"][0].get("report_revision", revision) if records["analysis"] else revision
    snapshot["report_revision"] = report_revision
    snapshot["arrays"] = {digest: {"key": digest, "shape": list(array.shape), "dtype": str(array.dtype)} for digest, array in arrays.items()}
    if any(prediction.get("provider") == "Local MagNET" and prediction.get("status") == "completed" for prediction in records["prediction"]):
        snapshot["local_prediction_reference"] = local_model_reference()
    portable = _json(_without_machine_paths(snapshot))   # what is written out; the records read above stay as saved
    prefix = output_dir / f"report-revision-{revision:04d}"
    paths = {extension: str(prefix.with_suffix("." + extension)) for extension in ("csv", "json", "sdf")}
    paths["arrays"] = str(prefix.with_suffix(".arrays.npz"))
    array_buffer = io.BytesIO()
    np.savez_compressed(array_buffer, **arrays)
    _atomic_write(Path(paths["arrays"]), array_buffer.getvalue())
    _atomic_write(Path(paths["sdf"]), sdf_text.encode("utf-8"))
    _atomic_write(Path(paths["csv"]), csv_buffer.getvalue().encode("utf-8-sig"))
    _atomic_write(Path(paths["json"]), portable.encode("utf-8"))
    paths["revision"] = revision
    return paths
