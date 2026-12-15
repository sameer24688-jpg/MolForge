"""P1.3 — the fingerprint cache invalidates when the spec or the dataset changes."""

from __future__ import annotations

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.fp.backends import rdkit_cpu
from rdkitai.engine.fp.spec import FingerprintSpec
from rdkitai.engine.fp.store import fp_store

SMILES = ["CCO", "c1ccccc1", "CC(=O)O", "CCN(CC)CC"]


def _compute(ds: Dataset, spec: FingerprintSpec) -> int:
    params = {k: v for k, v in spec.to_dict().items() if k != "library_version"}
    before = rdkit_cpu.FINGERPRINTS_COMPUTED
    REGISTRY.execute("compute_fingerprint", ds, params)
    return rdkit_cpu.FINGERPRINTS_COMPUTED - before


def test_spec_hash_change_invalidates_cache():
    ds = Dataset(pd.DataFrame({"SMILES": SMILES}), smiles_col="SMILES")
    fp_store.clear()

    ecfp4 = FingerprintSpec()  # radius 2
    ecfp6 = FingerprintSpec(radius=3)  # different hash

    first = _compute(ds, ecfp4)
    second = _compute(ds, ecfp4)  # same spec -> cached, zero new
    third = _compute(ds, ecfp6)  # different spec -> recompute

    assert first == len(SMILES)
    assert second == 0
    assert third == len(SMILES)
    assert ecfp4.hash() != ecfp6.hash()
    assert fp_store.get(ds.uid, ecfp4.hash()) is not None
    assert fp_store.get(ds.uid, ecfp6.hash()) is not None


def test_filter_invalidates_cache():
    ds = Dataset(pd.DataFrame({"SMILES": SMILES}), smiles_col="SMILES")
    fp_store.clear()

    spec = FingerprintSpec()
    _compute(ds, spec)
    assert fp_store.get(ds.uid, spec.hash()) is not None

    REGISTRY.execute("filter_valid", ds, {})  # removes nothing, but is a filter
    assert fp_store.get(ds.uid, spec.hash()) is None
