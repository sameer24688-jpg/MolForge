"""P7.3 — a GPU request that cannot run falls back loudly, never silently."""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.core.config import get_config
from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.fp import capabilities as caps
from rdkitai.engine.fp.routing import BRUTE_FORCE, choose_backend


@pytest.fixture
def cpu_only(monkeypatch):
    record = caps.Capabilities(
        cpu_count=4,
        fpsim2_available=True,
        fpsim2_version="0.7.5",
        cupy_available=False,
        cuda_available=False,
        backends={"rdkit_cpu": True, "fpsim2_cpu": True, "fpsim2_cuda": False},
    )
    monkeypatch.setattr(caps, "probe", lambda refresh=False: record)
    return record


def test_cuda_request_records_a_fallback_reason(cpu_only):
    choice = choose_backend(10, _spec(), requested_device="cuda", capabilities=cpu_only)
    assert choice.device == "cpu"
    assert choice.fallback_reason and "GPU requested" in choice.fallback_reason
    assert choice.provenance()["fallback_reason"].startswith("GPU requested")


def test_results_are_identical_when_the_gpu_is_unavailable(cpu_only, monkeypatch):
    config = get_config()
    previous = config.device
    frame = pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "N"]})

    config.device = "cpu"
    cpu_ds = Dataset(frame.copy())
    REGISTRY.execute("filter_similarity", cpu_ds, {"query": "CCO", "threshold": 0.3})
    cpu_rows = cpu_ds.smiles_list()

    config.device = "cuda"
    try:
        gpu_ds = Dataset(frame.copy())
        REGISTRY.execute(
            "filter_similarity", gpu_ds, {"query": "CCO", "threshold": 0.3}
        )
        gpu_rows = gpu_ds.smiles_list()
        params = gpu_ds.history[-1].params
    finally:
        config.device = previous

    assert gpu_rows == cpu_rows
    assert params["device"] == "cpu"
    assert params["backend"] == BRUTE_FORCE
    assert "GPU requested" in params["fallback_reason"]


def _spec():
    from rdkitai.engine.fp.spec import FingerprintSpec

    return FingerprintSpec()
