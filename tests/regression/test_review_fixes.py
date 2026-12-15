"""Regression tests for defects found in the Phase 1 + 2 critical review.

Each test documents the defect it guards. They were written against the
pre-fix behaviour and must keep passing.
"""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.fp.spec import FingerprintSpec
from rdkitai.engine.fp.store import fp_store


# ---------------------------------------------------------------------------
# R1 — mixtures must be flagged, never silently collapsed into one logD
# ---------------------------------------------------------------------------
def test_logd_flags_mixture_components():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO.c1ccccc1", "CCO"]}))
    REGISTRY.execute("compute_logd", ds, {})
    flags = ds.df["_rdkitai_flag"].tolist()
    assert "mixture" in flags[0]
    assert flags[1] == ""  # a single component is not a mixture


# ---------------------------------------------------------------------------
# R2 — per-pH flags accumulate (unit-level; see note)
#
# Note: no current molecule changes its flag between pH values, so the
# overwrite defect is latent through the public op. The merge is still the
# correct contract, so it is verified directly on the helper.
# ---------------------------------------------------------------------------
def test_merge_flag_accumulates_without_duplicates():
    from rdkitai.engine.ops_descriptors import _merge_flag

    assert _merge_flag("", "") == ""
    assert _merge_flag("", "zwitterion_dominant") == "zwitterion_dominant"
    assert _merge_flag("zwitterion_dominant", "") == "zwitterion_dominant"
    merged = _merge_flag("unparseable", "zwitterion_dominant")
    assert merged == "unparseable;zwitterion_dominant"
    assert _merge_flag(merged, "unparseable") == merged  # no duplicates


def test_logd_unparseable_flag_recorded_for_any_ph():
    ds = Dataset(pd.DataFrame({"SMILES": ["not_a_smiles", "CCO"]}))
    REGISTRY.execute("compute_logd", ds, {"pH": [7.4, 1.0]})
    assert "unparseable" in ds.df["_rdkitai_flag"].iloc[0]
    assert pd.isna(ds.df["LogD_pH7.4"].iloc[0])


# ---------------------------------------------------------------------------
# R3 — an all-missing range column must refuse, not silently empty the library
# ---------------------------------------------------------------------------
def test_range_filter_refuses_all_missing_column():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "CCN"], "MW": [None, None]}))
    with pytest.raises(ValueError, match="has no values"):
        REGISTRY.execute("filter_numeric_range", ds, {"column": "MW", "min": 0})
    assert len(ds) == 2  # the library is untouched


def test_range_filter_refuses_inverted_bounds():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"], "MW": [46.0]}))
    with pytest.raises(ValueError, match="greater than max"):
        REGISTRY.execute("filter_numeric_range", ds, {"column": "MW", "min": 10, "max": 1})


def test_range_filter_partial_missing_still_works():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "CCN"], "MW": [46.0, None]}))
    REGISTRY.execute("filter_numeric_range", ds, {"column": "MW", "min": 0})
    assert ds.smiles_list() == ["CCO"]


# ---------------------------------------------------------------------------
# R4 — diversity_pick must never return two identical molecules
# ---------------------------------------------------------------------------
def test_diversity_pick_returns_distinct_molecules_only():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "CCO", "CCO"]}))
    REGISTRY.execute("diversity_pick", ds, {"n": 2, "preset": "ECFP4-2048"})
    assert ds.smiles_list() == ["CCO"]  # one distinct molecule exists


def test_diversity_pick_mixed_duplicates_picks_all_distinct():
    smi = ["CCO", "CCO", "c1ccccc1", "c1ccccc1", "CCCCCC"]
    ds = Dataset(pd.DataFrame({"SMILES": smi}))
    REGISTRY.execute("diversity_pick", ds, {"n": 3, "preset": "ECFP4-2048"})
    assert len(ds) == 3
    assert len(set(ds.smiles_list())) == 3


def test_diversity_pick_empty_dataset():
    ds = Dataset(pd.DataFrame({"SMILES": []}))
    REGISTRY.execute("diversity_pick", ds, {"n": 3, "preset": "ECFP4-2048"})
    assert len(ds) == 0


def test_diversity_pick_records_requested_and_distinct():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "CCO", "CCN"]}))
    REGISTRY.execute("diversity_pick", ds, {"n": 5, "preset": "ECFP4-2048"})
    params = ds.history[-1].params
    assert params["n_requested"] == 5
    assert params["n_distinct"] == 2


# ---------------------------------------------------------------------------
# R5 — undo/redo keeps the fingerprint cache consistent with the molecules
# ---------------------------------------------------------------------------
def test_fingerprint_cache_invalidated_by_salt_strip():
    ds = Dataset(pd.DataFrame({"SMILES": ["CC(=O)[O-].[Na+]"]}))
    REGISTRY.execute("compute_fingerprint", ds, {"preset": "ECFP4-2048"})
    h = FingerprintSpec.from_preset("ECFP4-2048").hash()
    assert fp_store.get(ds.uid, h) is not None
    REGISTRY.execute("strip_salts", ds, {})
    assert fp_store.get(ds.uid, h) is None
