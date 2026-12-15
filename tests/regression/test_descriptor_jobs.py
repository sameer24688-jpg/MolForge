"""P2.3 — n_jobs equivalence and fingerprint-counter aggregation."""

from __future__ import annotations

import pandas as pd

from rdkitai.core.config import get_config
from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.fp.backends import rdkit_cpu

_BASE = [
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "CCN",
    "CC(=O)Nc1ccccc1",
    "c1ccncc1",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "O=C(O)CCc1ccccc1",
]
SMILES = _BASE * 250  # 2000 rows


def test_descriptor_n_jobs_equivalence(monkeypatch):
    cfg = get_config()
    monkeypatch.setattr(cfg, "chunk_size", 128)

    ds1 = Dataset(pd.DataFrame({"SMILES": SMILES}))
    monkeypatch.setattr(cfg, "n_jobs", 1)
    REGISTRY.execute("compute_mw", ds1, {})

    ds2 = Dataset(pd.DataFrame({"SMILES": SMILES}))
    monkeypatch.setattr(cfg, "n_jobs", 2)
    REGISTRY.execute("compute_mw", ds2, {})

    assert ds1.df["MW"].tolist() == ds2.df["MW"].tolist()


def test_filter_n_jobs_equivalence(monkeypatch):
    cfg = get_config()
    monkeypatch.setattr(cfg, "chunk_size", 128)

    ds1 = Dataset(pd.DataFrame({"SMILES": SMILES}))
    monkeypatch.setattr(cfg, "n_jobs", 1)
    REGISTRY.execute("filter_lipinski", ds1, {})

    ds2 = Dataset(pd.DataFrame({"SMILES": SMILES}))
    monkeypatch.setattr(cfg, "n_jobs", 2)
    REGISTRY.execute("filter_lipinski", ds2, {})

    assert ds1.df["SMILES"].tolist() == ds2.df["SMILES"].tolist()


def test_fingerprint_counter_aggregates_across_processes(monkeypatch):
    cfg = get_config()
    monkeypatch.setattr(cfg, "chunk_size", 256)
    monkeypatch.setattr(cfg, "n_jobs", 2)

    ds = Dataset(pd.DataFrame({"SMILES": SMILES[:1000]}))
    before = rdkit_cpu.FINGERPRINTS_COMPUTED
    REGISTRY.execute("compute_fingerprint", ds, {"preset": "ECFP4-2048"})
    after = rdkit_cpu.FINGERPRINTS_COMPUTED
    assert after - before == 1000

    # Second call must be a cache hit: zero new fingerprints.
    REGISTRY.execute("compute_fingerprint", ds, {"preset": "ECFP4-2048"})
    assert after == rdkit_cpu.FINGERPRINTS_COMPUTED


def test_descriptor_missing_values_are_na(monkeypatch):
    cfg = get_config()
    monkeypatch.setattr(cfg, "n_jobs", 1)
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "not_a_smiles"]}))
    REGISTRY.execute("compute_mw", ds, {})
    assert pd.isna(ds.df["MW"].iloc[1])
    assert "MW" in ds.df.columns
