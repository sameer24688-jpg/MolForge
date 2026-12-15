"""P7.4 — the device and backend are recorded, exported and replay-asserted."""

from __future__ import annotations

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.project import script_export, test_export


def _dataset() -> Dataset:
    return Dataset(
        pd.DataFrame(
            {"SMILES": ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "c1ccncc1"]}
        )
    )


def test_similarity_ops_record_device_and_backend():
    ds = _dataset()
    REGISTRY.execute("similarity_search", ds, {"query": "CCO"})
    params = ds.history[-1].params
    assert params["device"] in ("cpu", "cuda")
    assert params["backend"] in ("rdkit_cpu", "fpsim2_cpu", "fpsim2_cuda")
    assert isinstance(params["indexed"], bool)
    assert "backend_reason" in params

    REGISTRY.execute("filter_similarity", ds, {"query": "CCO", "threshold": 0.2})
    filtered = ds.history[-1].params
    assert filtered["device"] in ("cpu", "cuda")
    assert "backend" in filtered


def test_pipeline_export_mentions_the_device(tmp_path):
    ds = _dataset()
    REGISTRY.execute("similarity_search", ds, {"query": "CCO"})
    script = script_export.export_pipeline(ds, tmp_path / "out.csv")
    text = script.read_text(encoding="utf-8")
    assert "device: cpu" in text or "device: cuda" in text
    assert "backend:" in text


def test_generated_pytest_asserts_the_device():
    ds = _dataset()
    REGISTRY.execute("similarity_search", ds, {"query": "CCO"})
    module = test_export.build_test_module(ds)
    device = ds.history[-1].params["device"]
    assert f"params.get('device') == {device!r}" in module
