"""Scientific state invariants across controller, SQLite and numerical artifacts."""

import pytest

from reactionnmr.analysis import AnalysisController
from reactionnmr.models import BridgeError
from reactionnmr.store import Store


@pytest.fixture
def controller(tmp_path):
    with Store(tmp_path / "analysis.rnmr") as store:
        yield AnalysisController(store)


def spectrum(data=(1.0, 3.0, -0.5, 0.2), *, kind="1H", **extra):
    isotope = kind
    payload = {
        "kind": kind, "name": f"Fixture {kind}", "solvent": "CDCl3",
        "temperature": {"value": 298, "unit": "K"},
        "pulse_sequence": "single-pulse", "decoupling": "none", "editing": "none",
        "sign_convention": "positive absorption", "processing": {"phase": "reviewed", "baseline": "reviewed"},
        "axes": [{"isotope": isotope, "values": [4.0, 3.0, 2.0, 1.0],
                  "frequency_mhz": {"1H": 400.0, "13C": 100.0, "19F": 376.0}[kind],
                  "reference_compound": "TMS", "reference_convention": "internal TMS"}],
        "data": list(data), "features": [{"id": "peak-3", "positions": [3.0]}],
        "feature_kind": "line_peaks",
    }
    payload.update(extra)
    return payload


def test_sample_state_change_cannot_silently_join_same_sample_analysis(controller):
    revision = controller.store.revision
    with pytest.raises(BridgeError, match="different sample"):
        controller.add_experiment(spectrum(sample_state="after workup"))
    assert controller.store.revision == revision
    assert controller.store.list("experiment") == []
    assert controller.store.inspect_artifacts()["orphaned"] == []
