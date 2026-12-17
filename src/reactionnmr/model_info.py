"""Shared, sourced descriptions of the local prediction method and its limits."""
from __future__ import annotations

from typing import Any


LOCAL_MODEL_NAME = "MagNET-Zero + MagNET-PCM"
LOCAL_BENCHMARK_SOURCE = (
    "https://github.com/ekwan/MagNET/blob/"
    "2603923ed5412e943ea2128d491e9c54f907332f/analysis/code/"
    "test_delta22_analysis.py#L763-L792"
)
LOCAL_BENCHMARK_METHOD_SOURCE = (
    "https://github.com/ekwan/MagNET/blob/"
    "2603923ed5412e943ea2128d491e9c54f907332f/analysis/code/"
    "delta22.py#L603-L631"
)


def local_model_reference() -> dict[str, Any]:
    """Describe a published reference, without attributing its score to this app."""
    return {
        "model_family": LOCAL_MODEL_NAME,
        "benchmark": "DELTA22, published Figure 2A MagNET reference",
        "metric": "solvent-averaged mean held-out root-mean-square error",
        "units": "ppm",
        "rmse": {"1H": 0.1647203288369508, "13C": 1.7268703504301826},
        "target": "experimental chemical shifts",
        "dataset": "22 small molecules in 12 solvents; nitromethane excluded",
        "method": "100 molecule splits; scaling fit on 10 solutes and tested on the remainder",
        "source": LOCAL_BENCHMARK_SOURCE,
        "method_source": LOCAL_BENCHMARK_METHOD_SOURCE,
        "local_validation": "No independent accuracy benchmark for this app's single-conformer predictions",
        "interpretation": "Reference error, not a per-peak confidence interval or a probability of presence",
    }
