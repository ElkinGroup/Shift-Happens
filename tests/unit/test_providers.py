from __future__ import annotations

import pytest

from reactionnmr.analysis import AnalysisController
from reactionnmr.providers import ProviderWorkflow
from reactionnmr.store import Store


def test_a_job_of_a_kind_the_app_no_longer_runs_is_not_resumed(tmp_path):
    with Store(tmp_path / "workflow.rnmr") as store:
        workflow = ProviderWorkflow(AnalysisController(store), coordinator=None)
        with pytest.raises(ValueError, match="cannot be resumed"):
            workflow.resume({"kind": "Rowan NMR prediction", "state": "outcome-unknown"})
