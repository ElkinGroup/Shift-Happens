"""Bounded background execution with persisted stages and honest recovery.

Callbacks run on the worker thread: GUI consumers must marshal notifications
through their own event loop. Work may cache artifacts, but must leave scientific
report changes to a controller which checks the captured revision.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import logging
import threading
from typing import Any, Callable
import uuid

from .store import Store


STATES = frozenset({
    "queued", "running", "awaiting-native-action", "completed", "failed",
    "cancelled", "deferred", "outcome-unknown",
})
TERMINAL_STATES = frozenset({"completed", "failed", "cancelled"})
_LOGGER = logging.getLogger(__name__)
Work = Callable[[dict[str, Any], threading.Event], dict[str, Any]]
Listener = Callable[[dict[str, Any]], None]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _copy(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


class OutcomeUnknown(RuntimeError):
    """Submission might have succeeded; reconcile before any paid retry."""


class AwaitingNativeAction(RuntimeError):
    """A supported desktop action needs explicit completion or inspection."""


class DeferredJob(RuntimeError):
    """Work cannot proceed under the current provider/budget configuration."""


class JobCoordinator:
    def __init__(self, store: Store, max_workers: int = 2):
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        self.store = store
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="reactionnmr")
        self._lock = threading.RLock()
        self._events: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[None]] = {}
        self._listeners: list[Listener] = []
        self._shutdown = False

    def subscribe(self, callback: Listener) -> Callable[[], None]:
        if not callable(callback):
            raise TypeError("Job subscriber must be callable")
        with self._lock:
            self._listeners.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                if callback in self._listeners:
                    self._listeners.remove(callback)

        return unsubscribe

    def _notify(self, job: dict[str, Any]) -> None:
        with self._lock:
            callbacks = tuple(self._listeners)
        for callback in callbacks:
            try:
                callback(_copy(job))
            except Exception:
                # Do not log the input, result, or exception text: they may contain chemical data/secrets.
                _LOGGER.warning("A job notification subscriber failed")

    def submit(
        self, kind: str, inputs: dict[str, Any], work: Work,
        target_revision: int | None = None, idempotent: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("Job kind must be nonempty")
        if not isinstance(inputs, dict):
            raise TypeError("Job inputs must be a dictionary")
        if not callable(work):
            raise TypeError("Job work must be callable")
        captured_inputs = _copy(inputs)
        with self._lock:
            if self._shutdown:
                raise RuntimeError("Job coordinator has shut down")
            revision = self.store.revision if target_revision is None else target_revision
            if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
                raise ValueError("Target revision must be a nonnegative integer")
            timestamp = _now()
            job = self.store.put("job", {
                "id": str(uuid.uuid4()), "kind": kind, "inputs": captured_inputs,
                "input_hash": hashlib.sha256(json.dumps(captured_inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "revision": revision, "target_revision": revision, "state": "queued", "stage": "Queued",
                "created_at": timestamp, "updated_at": timestamp, "idempotent": bool(idempotent),
                "attempt_history": [], "remote_id": None, "submission_attempted": False,
                "local_cancelled": False, "remote_cancel_status": None,
                "result": None, "applied": False, "stale": False, "error": None,
                "completed_units": None, "total_units": None,
            })
            cancelled = threading.Event()
            self._events[job["id"]] = cancelled
        self._notify(job)
        with self._lock:
            # A listener may cancel immediately after acknowledgment.
            if cancelled.is_set():
                self._events.pop(job["id"], None)
                return job
            if self._shutdown:
                job.update(state="deferred", stage="Coordinator shut down before work started", updated_at=_now())
                self._events.pop(job["id"], None)
                return self.store.put("job", job)
            future = self._executor.submit(self._run, job["id"], work, cancelled)
            self._futures[job["id"]] = future
            future.add_done_callback(lambda _future: self._finished(job["id"]))
        return job

    def _finished(self, job_id: str) -> None:
        with self._lock:
            self._futures.pop(job_id, None)
            self._events.pop(job_id, None)

    def holds(self, job_id: str) -> bool:
        """Whether this coordinator has the job in hand, from its submission until its work has ended. A job the store
        still shows queued or running that no coordinator holds was left by a program that ended before the job did
        (``recover`` classifies it)."""
        with self._lock:
            return job_id in self._events

    def update(self, job_id: str, **changes: Any) -> dict[str, Any]:
        """Persist worker progress or a remote receipt without changing inputs."""
        if {"id", "kind", "inputs", "input_hash", "revision", "target_revision", "created_at"}.intersection(changes):
            raise ValueError("Captured job identity, inputs, and revision cannot be changed")
        if "state" in changes and changes["state"] not in STATES:
            raise ValueError("Unknown job state")
        if "stage" in changes and (not isinstance(changes["stage"], str) or not changes["stage"].strip()):
            raise ValueError("Job stage must be nonempty")
        with self._lock, self.store.transaction():
            job = self.store.get("job", job_id)
            if job["state"] in TERMINAL_STATES:
                return job
            job.update(_copy(changes))
            job["updated_at"] = _now()
            completed, total = job.get("completed_units"), job.get("total_units")
            for value in (completed, total):
                if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                    raise ValueError("Progress units must be nonnegative integers or null")
            if completed is not None and total is not None and completed > total:
                raise ValueError("Completed progress cannot exceed total units")
            job = self.store.put("job", job)
        self._notify(job)
        return job

    def _run(self, job_id: str, work: Work, cancelled: threading.Event) -> None:
        with self._lock, self.store.transaction():
            job = self.store.get("job", job_id)
            if cancelled.is_set() or job["state"] == "cancelled":
                return
            job.update(state="running", stage="Starting", started_at=_now(), updated_at=_now())
            job["attempt_history"].append({"started_at": job["started_at"], "state": "running"})
            job = self.store.put("job", job)
        self._notify(job)
        try:
            result = work(_copy(job), cancelled)
            if not isinstance(result, dict):
                raise TypeError("Job results must be dictionaries")
            result = _copy(result)
            with self._lock, self.store.transaction():
                current = self.store.get("job", job_id)
                if current["state"] in ("completed", "failed"):
                    return
                stale = current["revision"] != self.store.revision
                is_cancelled = cancelled.is_set() or current["state"] == "cancelled"
                cached = self.store.put("job-result", {
                    "id": job_id, "job_id": job_id, "revision": current["revision"],
                    "result": result, "stale": stale, "cancelled": is_cancelled, "created_at": _now(),
                })
                current.update(
                    result=cached["result"], output_id=cached["id"], stale=stale,
                    applied=not stale and not is_cancelled, updated_at=_now(), finished_at=_now(),
                )
                if not is_cancelled:
                    current.update(state="completed", stage="Completed for an earlier revision" if stale else "Completed")
                current["attempt_history"][-1].update(state=current["state"], finished_at=current["finished_at"])
                current = self.store.put("job", current)
            self._notify(current)
        except Exception as error:
            with self._lock, self.store.transaction():
                current = self.store.get("job", job_id)
                if cancelled.is_set() or current["state"] in TERMINAL_STATES:
                    return
                if isinstance(error, OutcomeUnknown) or (
                    isinstance(error, TimeoutError) and current.get("submission_attempted")
                    and not current.get("remote_id")
                ):
                    state, stage = "outcome-unknown", "Submission outcome requires provider reconciliation"
                elif isinstance(error, AwaitingNativeAction):
                    state, stage = "awaiting-native-action", "Awaiting native completion"
                elif isinstance(error, DeferredJob):
                    state, stage = "deferred", "Work deferred"
                else:
                    state, stage = "failed", "Failed"
                current.update(
                    state=state, stage=stage, updated_at=_now(), finished_at=_now(),
                    error={"code": type(error).__name__, "message": str(error)}, applied=False,
                )
                current["attempt_history"][-1].update(state=state, finished_at=current["finished_at"])
                current = self.store.put("job", current)
            self._notify(current)

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Acknowledge local cancellation immediately; never invent remote success."""
        with self._lock, self.store.transaction():
            job = self.store.get("job", job_id)
            if job["state"] in TERMINAL_STATES:
                return job
            event = self._events.get(job_id)
            if event is not None:
                event.set()
            job.update(
                state="cancelled", stage="Cancelled locally", local_cancelled=True,
                cancelled_at=_now(), updated_at=_now(), applied=False,
                cancellation={"previous_state": job["state"], "requested_at": _now()},
                remote_cancel_status="not-confirmed" if job.get("remote_id") or job.get("submission_attempted") else "not-needed",
            )
            job = self.store.put("job", job)
            future = self._futures.get(job_id)
            if future is not None:
                future.cancel()
        self._notify(job)
        return job

    def recover(self) -> list[dict[str, Any]]:
        """Classify persisted interruptions; never re-submit a cloud/native job.

        Safe local work receives ``retryable=True`` for an explicit controller
        retry with freshly provided work. Jobs with receipts require read-only
        reconciliation; unknown submission outcomes cannot be auto-retried.
        """
        recovered = []
        with self._lock, self.store.transaction():
            for job in self.store.list("job"):
                if job["id"] in self._events or job.get("state") in TERMINAL_STATES:
                    continue
                previous = job.get("state")
                if job.get("remote_id"):
                    job.update(state="deferred", stage="Recover provider job using its remote identifier")
                    action, retryable = "poll-existing-remote-job", False
                elif previous == "awaiting-native-action" or job.get("native_receipt"):
                    job.update(state="awaiting-native-action", stage="Inspect interrupted native operation")
                    action, retryable = "inspect-native-receipt", False
                elif previous == "outcome-unknown" or job.get("submission_attempted"):
                    job.update(state="outcome-unknown", stage="Submission outcome requires provider reconciliation")
                    action, retryable = "reconcile-provider-submission", False
                elif previous == "queued" or job.get("idempotent") or job.get("recovery", {}).get("retryable"):
                    job.update(state="deferred", stage="Interrupted work can be retried")
                    action, retryable = "retry-idempotent-work", True
                elif previous == "deferred":
                    action, retryable = "review-deferred-work", False
                else:
                    job.update(state="outcome-unknown", stage="Inspect interrupted non-idempotent operation")
                    action, retryable = "inspect-operation-outcome", False
                job.update(
                    recovery={"previous_state": previous, "action": action, "retryable": retryable},
                    updated_at=_now(), applied=False,
                )
                recovered.append(self.store.put("job", job))
        for job in recovered:
            self._notify(job)
        return recovered

    def shutdown(self, wait: bool = False) -> None:
        """Stop accepting work. Keep the store open until active workers finish."""
        with self._lock:
            self._shutdown = True
        self._executor.shutdown(wait=wait)

    def __enter__(self) -> JobCoordinator:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.shutdown(wait=True)
