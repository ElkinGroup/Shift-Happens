import threading

import pytest

from reactionnmr.jobs import AwaitingNativeAction, DeferredJob, JobCoordinator, OutcomeUnknown
from reactionnmr.store import Store


def test_old_result_is_cached_but_cannot_update_new_report(tmp_path):
    with Store(tmp_path) as store:
        coordinator = JobCoordinator(store)
        started, release = threading.Event(), threading.Event()

        def work(job, cancelled):
            started.set()
            assert release.wait(5)
            return {"native_score": 0.91}

        job = coordinator.submit("match", {}, work)
        assert started.wait(5)
        store.bump_revision("Target re-referenced")
        release.set()
        coordinator.shutdown(wait=True)
        completed = store.get("job", job["id"])
        assert completed["state"] == "completed"
        assert completed["stale"] is True
        assert completed["applied"] is False
        assert store.get("job-result", job["id"])["result"]["native_score"] == 0.91
        assert store.list("match") == []


@pytest.mark.parametrize("exception,state", [
    (OutcomeUnknown("Lost submission acknowledgement"), "outcome-unknown"),
    (AwaitingNativeAction("Finish in Mnova"), "awaiting-native-action"),
    (DeferredJob("Provider not configured"), "deferred"),
    (ValueError("Malformed response"), "failed"),
])
def test_deferred_and_failed_work_record_distinct_error_states(tmp_path, exception, state):
    with Store(tmp_path) as store:
        coordinator = JobCoordinator(store)

        def work(job, cancelled):
            raise exception

        job = coordinator.submit("prediction", {}, work)
        coordinator.shutdown(wait=True)
        result = store.get("job", job["id"])
        assert result["state"] == state
        assert result["error"]["code"] == type(exception).__name__
        assert result["result"] is None


def test_timeout_after_paid_submission_is_unknown_and_never_retried(tmp_path):
    with Store(tmp_path) as store:
        coordinator = JobCoordinator(store)

        def work(job, cancelled):
            coordinator.update(job["id"], stage="Submitting to provider", submission_attempted=True)
            raise TimeoutError("No acknowledgement")

        job = coordinator.submit("paid-prediction", {}, work)
        coordinator.shutdown(wait=True)
        assert store.get("job", job["id"])["state"] == "outcome-unknown"
        restarted = JobCoordinator(store)
        recovered = restarted.recover()
        restarted.shutdown(wait=True)
        assert recovered[0]["recovery"]["retryable"] is False
        assert recovered[0]["recovery"]["action"] == "reconcile-provider-submission"


def test_restart_requires_receipt_inspection_and_only_flags_safe_retries(tmp_path):
    with Store(tmp_path) as store:
        for job in [
            {"id": "remote", "state": "running", "remote_id": "provider-uuid"},
            {"id": "native", "state": "running", "native_receipt": {"operation": "search"}},
            {"id": "unknown", "state": "running", "submission_attempted": True},
            {"id": "safe", "state": "running", "idempotent": True},
            {"id": "queued", "state": "queued"},
            {"id": "completed", "state": "completed"},
        ]:
            store.put("job", job)
        coordinator = JobCoordinator(store)
        recovered = {job["id"]: job for job in coordinator.recover()}
        coordinator.shutdown(wait=True)
        assert "completed" not in recovered
        assert recovered["remote"]["recovery"]["action"] == "poll-existing-remote-job"
        assert recovered["native"]["state"] == "awaiting-native-action"
        assert recovered["unknown"]["state"] == "outcome-unknown"
        assert recovered["safe"]["recovery"]["retryable"] is True
        assert recovered["queued"]["recovery"]["retryable"] is True


def test_truthful_progress_and_listener_errors_do_not_break_work(tmp_path):
    with Store(tmp_path) as store:
        coordinator = JobCoordinator(store)
        updates = []
        unsubscribe = coordinator.subscribe(lambda job: updates.append(job))
        coordinator.subscribe(lambda job: (_ for _ in ()).throw(ValueError("Listener failed")))

        def work(job, cancelled):
            coordinator.update(job["id"], stage="Fetching results", completed_units=1, total_units=3)
            with pytest.raises(ValueError, match="exceed"):
                coordinator.update(job["id"], completed_units=4)
            with pytest.raises(ValueError, match="cannot be changed"):
                coordinator.update(job["id"], revision=3)
            return {"completed": True}

        job = coordinator.submit("local", {}, work)
        coordinator.shutdown(wait=True)
        unsubscribe()
        assert store.get("job", job["id"])["state"] == "completed"
        assert [job["state"] for job in updates][0] == "queued"
        assert updates[-1]["state"] == "completed"
        assert any(job["stage"] == "Fetching results" for job in updates)
