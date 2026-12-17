"""Local shift and coupling prediction jobs with resumable identities."""

from __future__ import annotations

import json

from .jobs import DeferredJob
from .models import input_hash, timestamp


def load_settings(store):
    records = store.list("settings")
    return (
        records[0]
        if records
        else {
            "id": "project-policy",
            "nmr_solvent": "chloroform",
        }
    )


class ProviderWorkflow:
    def __init__(self, controller, coordinator):
        self.controller = controller
        self.store = controller.store
        self.coordinator = coordinator

    def predict_couplings(self, candidate_id, *, solvent=None):
        """Generate atom-mapped J values locally without replacing shift results."""
        from .adapters import native_couplings as native
        settings = load_settings(self.store)
        solvent = solvent or settings.get("nmr_solvent")
        candidate = self.store.get("candidate", candidate_id)
        molecule = self.store.get("molecule", candidate["molecule_id"])
        request, error = None, None
        try:
            request, key = native.prepare(molecule, solvent, settings)
        except (native.CouplingError, OSError, ValueError) as exc:
            error = str(exc)
            key = input_hash({"molecule": molecule["id"], "solvent": solvent, "error": error})
        kind = "Mnova coupling prediction"

        def work(job, cancelled):
            if cancelled.is_set():
                return {}
            if error:
                raise DeferredJob(error)
            try:
                cached = self.store.list("coupling-prediction", candidate_id=candidate_id,
                                         cache_key=key, status="completed")
                if cached:
                    saved_request = dict(request, request_id=cached[-1]["request_id"],
                                         mol_sha256=cached[-1]["request_mol_sha256"])
                    raw = json.loads(self.store.read_artifact(cached[-1]["raw_response_hash"]))
                    bundle = native.normalize_result(raw, saved_request)
                else:
                    bundle, raw = native.run(request, self.store.path / ".native-coupling-jobs",
                        cancelled, lambda stage: self.coordinator.update(job["id"], stage=stage))
                with self.controller.lock, self.store.transaction():
                    if cancelled.is_set() or self.store.get("job", job["id"])["state"] == "cancelled":
                        return {}
                    current = self.store.get("candidate", candidate_id)
                    current_mol = self.store.get("molecule", current["molecule_id"])
                    if current_mol != molecule:
                        raise DeferredJob("The molecular structure changed; regenerate J values.")
                    prediction = cached[-1] if cached else self.store.put("coupling-prediction", {
                        "candidate_id": candidate_id, "molecule_id": molecule["id"],
                        "provider": native.ENGINE, "cache_key": key, "status": "completed",
                        "bundle": bundle, "request_id": raw["request_id"],
                        "request_mol_sha256": raw["mol_sha256"],
                        "raw_response_hash": self.store.write_artifact(json.dumps(raw, allow_nan=False).encode(), ".json"),
                        "created_at": timestamp()})
                    result = {"coupling_prediction_id": prediction["id"], "cache_hit": bool(cached),
                              "couplings": len(bundle["couplings"]), "warnings": bundle["warnings"]}
                    self.controller.change("Predicted J values saved; first-order splitting available")
                    finished = timestamp()
                    completed = self.store.get("job", job["id"])
                    completed.update(state="completed", stage="J values ready" + (" - reused saved result" if cached else " - Mnova / Modgraph"),
                        result=result, applied=True, finished_at=finished, updated_at=finished, output_id=job["id"])
                    if completed.get("attempt_history"):
                        completed["attempt_history"][-1].update(state="completed", finished_at=finished)
                    self.store.put("job-result", {"id": job["id"], "job_id": job["id"], "revision": job["revision"],
                        "result": result, "stale": False, "cancelled": False, "created_at": finished})
                    self.store.put("job", completed)
                self.coordinator._notify(completed)
                return result
            except native.CouplingCancelled:
                cancelled.set()
                self.coordinator.update(job["id"], state="cancelled", stage="Coupling prediction stopped")
                return {}
            except (native.CouplingError, OSError) as exc:
                raise DeferredJob(str(exc)) from None

        with self.controller.lock:
            previous = self.store.list("job", kind=kind)
            for job in previous:
                if (job.get("inputs", {}).get("cache_key") == key
                        and job.get("inputs", {}).get("candidate_id") == candidate_id
                        and job["state"] in ("queued", "running")):
                    return job
            submitted = self.coordinator.submit(kind, {"candidate_id": candidate_id, "cache_key": key,
                "solvent": solvent, "request": request}, work, idempotent=True)
            for job in previous:
                if (job.get("inputs", {}).get("candidate_id") == candidate_id
                        and job["state"] == "deferred" and not job.get("superseded_by")):
                    job["superseded_by"] = submitted["id"]
                    self.store.put("job", job)
            return submitted

    def combined_predict(self, candidate_id, resume_job=None, *, solvent=None):
        """Predict a compound's shifts with the local models (``CombinedAdapter``) as a job; a saved prediction made
        for the same request is reused."""
        from .adapters.combined import (PROVIDER as engine, CombinedAdapter, CombinedPredictionError,
                                        CombinedPredictionCancelled, main_model_failed)

        settings = load_settings(self.store)
        if solvent:
            settings = dict(settings, nmr_solvent=solvent)
        job_kind = engine + " NMR prediction"
        errors = (CombinedPredictionError, ValueError)
        candidate = self.store.get("candidate", candidate_id)
        molecule = self.store.get("molecule", candidate["molecule_id"])
        preparation_error = None
        request = expected = adapter = None
        try:
            if resume_job and resume_job.get("inputs", {}).get("request"):
                request = resume_job["inputs"]["request"]
                adapter = CombinedAdapter(settings, captured=request)
                captured = {"molblock": request["mol_block"], "atom_ids": request["atom_ids"],
                            "identity_key": request["identity_key"]}
                request, expected, key = adapter.prepare(captured, request["solvent"])
                if request["identity_key"] != molecule["identity_key"]:
                    raise CombinedPredictionError("The candidate identity changed; create a new local prediction request.")
            else:
                adapter = CombinedAdapter(settings)
                request, expected, key = adapter.prepare(molecule, settings.get("nmr_solvent", "chloroform"))
        except errors as error:
            preparation_error = str(error)
            key = input_hash({"provider": engine, "identity": molecule["identity_key"],
                              "molblock": molecule.get("molblock"), "solvent": settings.get("nmr_solvent"),
                              "deferred_reason": preparation_error})

        def work(job, cancelled):
            if cancelled.is_set():
                return {}
            if preparation_error:
                with self.controller.lock:
                    current = self.store.get("candidate", candidate_id)
                    current["status"] = "Local prediction deferred: " + preparation_error
                    self.store.put("candidate", current)
                    self.controller.change("Local prediction deferred; hypothesis retained")
                raise DeferredJob(preparation_error)

            def publish(bundle, cached=None):
                with self.controller.lock, self.store.transaction():
                    if cancelled.is_set() or self.store.get("job", job["id"])["state"] == "cancelled":
                        return {}
                    current = self.store.get("candidate", candidate_id)
                    if current["molecule_id"] != molecule["id"]:
                        raise DeferredJob("The candidate molecule changed; request a fresh local prediction.")
                    if cached is None:
                        artifact = self.store.write_artifact(json.dumps(bundle, allow_nan=False).encode(), ".json")
                        prediction = self.store.put("prediction", {
                            "candidate_id": candidate_id, "molecule_id": molecule["id"],
                            "provider": bundle.get("provider", engine), "route": engine,
                            "cache_key": key, "status": "completed",
                            "bundle": bundle, "raw_response_hash": artifact,
                            "representation": "resonance_centers", "preview": True,
                            "created_at": timestamp()})
                    elif cached["candidate_id"] != candidate_id:
                        # The structure was listed before under another id (a compound removed and added again, an
                        # analysis cleared and run again): the saved prediction is kept for this compound as well,
                        # since every reader finds a prediction by its compound, and without one it is "Not checked".
                        prediction = self.store.put("prediction", dict(
                            {field: value for field, value in cached.items() if field != "id"},
                            candidate_id=candidate_id, molecule_id=molecule["id"], created_at=timestamp()))
                    else:
                        prediction = cached
                    current["status"] = (bundle.get("provider", engine) + " shifts available" +
                        ("; reference fallback" if bundle.get("combined_prediction", {}).get("fallback_used") else
                         "; independent reference check " + bundle.get("combined_prediction", {}).get("reference_state", "unavailable")))
                    self.store.put("candidate", current)
                    result = {"prediction_id": prediction["id"], "cache_hit": cached is not None,
                              "timings_seconds": bundle.get("raw_response", {}).get("timings_seconds", {}),
                              "device": bundle.get("raw_response", {}).get("device"),
                              "model": bundle.get("model", bundle.get("provider", engine))}
                    self.controller.change("Local resonance centers added; native evidence remains unassessed")
                    # cancel() sets its event inside this same store transaction.
                    # Commit publication and terminal job state together, so a
                    # later cancel cannot label already-published output cancelled.
                    completed_job = self.store.get("job", job["id"])
                    finished = timestamp()
                    complete_stage = ("Prediction ready - reused saved result" if cached is not None
                                      else "Prediction ready - calculated locally")
                    completed_job.update(state="completed", stage=complete_stage,
                        result=result, applied=True, finished_at=finished, updated_at=finished)
                    history = completed_job.get("attempt_history", [])
                    if history:
                        history[-1].update(state="completed", finished_at=finished)
                    self.store.put("job-result", {"id": job["id"], "job_id": job["id"],
                        "revision": job.get("revision", self.store.revision), "result": result,
                        "stale": False, "cancelled": False, "created_at": finished})
                    completed_job["output_id"] = job["id"]
                    self.store.put("job", completed_job)
                notify = getattr(self.coordinator, "_notify", None)
                if notify:
                    notify(completed_job)
                return result

            try:
                self.coordinator.update(job["id"], stage="Checking pinned local worker and model files")
                adapter.validate_assets(cancelled)
                if cancelled.is_set():
                    return {}
                cached = sorted(self.store.list("prediction", cache_key=key, status="completed"),
                                key=lambda record: record["candidate_id"] != candidate_id)   # this compound's own first
                # the key is made before the run and says nothing of how the run went
                cached = [record for record in cached if not main_model_failed(record["bundle"], request)]
                if cached:
                    self.coordinator.update(job["id"], stage="Reusing matching saved prediction; checking its receipt")
                    adapter.validate_result(cached[0]["bundle"], request, expected)
                    return publish(cached[0]["bundle"], cached[0])
                with self.controller.lock, self.store.transaction():
                    request_hash = self.store.write_artifact(json.dumps(request, allow_nan=False).encode(), ".json")
                    self.store.put("prediction-request", {"job_id": job["id"], "candidate_id": candidate_id,
                        "cache_key": key, "provider": engine, "input_hash": request_hash,
                        "status": "prepared"})
                self.coordinator.update(job["id"], stage="Waiting for the local inference worker")
                bundle = adapter.run(request, expected, self.store.path / ".local-worker-jobs" / job["id"],
                    cancelled, lambda stage: self.coordinator.update(job["id"], stage=stage))
                return publish(bundle)
            except CombinedPredictionCancelled:
                cancelled.set()
                self.coordinator.update(job["id"], state="cancelled", stage="Local worker stopped; no prediction published")
                return {}
            except CombinedPredictionError as error:
                with self.controller.lock:
                    current = self.store.get("candidate", candidate_id)
                    current["status"] = "Local prediction deferred: " + str(error)
                    self.store.put("candidate", current)
                    self.controller.change("Local prediction deferred; inspect runtime or structure coverage")
                raise DeferredJob(str(error)) from None

        def left(job):
            """Whether a program that ended left the job queued or running: nothing works on it any more. Read again
            once the coordinator says it does not hold the job, since one of its own may have ended meanwhile."""
            return (job["state"] in ("queued", "running") and not self.coordinator.holds(job["id"])
                    and self.store.get("job", job["id"])["state"] in ("queued", "running"))

        with self.controller.lock:
            previous_jobs = self.store.list("job", kind=job_kind)
            if any(left(job) for job in previous_jobs):
                # Set aside as interrupted, and the request is made again below instead of waiting for an answer
                # that cannot come.
                self.coordinator.recover()
                previous_jobs = self.store.list("job", kind=job_kind)
            for existing in previous_jobs:
                if existing.get("inputs", {}).get("cache_key") == key and existing["state"] in ("queued", "running"):
                    return existing
            submitted = self.coordinator.submit(job_kind, {
                "candidate_id": candidate_id, "molecule_id": molecule["id"], "cache_key": key,
                "request": request, "expected_atom_map": expected}, work, idempotent=True)
            for previous in previous_jobs:
                if previous.get("inputs", {}).get("candidate_id") == candidate_id and previous["state"] == "deferred" and not previous.get("superseded_by"):
                    previous["superseded_by"] = submitted["id"]
                    self.store.put("job", previous)
            return submitted

    def resume(self, job):
        if job["kind"] == "Mnova coupling prediction":
            return self.predict_couplings(job["inputs"]["candidate_id"], solvent=job["inputs"].get("solvent"))
        if job["kind"] == "Combined local NMR prediction":
            return self.combined_predict(job["inputs"]["candidate_id"], resume_job=job)
        raise ValueError(f"A {job['kind']} job cannot be resumed.")
