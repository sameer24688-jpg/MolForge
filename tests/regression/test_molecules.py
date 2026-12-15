"""P2.1 — SMILES is the source of truth; molecules are derived, not stored."""

from __future__ import annotations

import pandas as pd

from rdkitai.engine.dataset import Dataset


def test_no_mol_list_in_slots():
    assert "_mols" not in Dataset.__slots__


def test_mols_are_derived_not_stored():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))
    assert len(ds._mol_cache) == 0  # construction parses nothing
    mols = ds.mols
    assert mols[0] is not None and mols[1] is not None
    assert len(ds._mol_cache) <= ds._mol_cache.capacity


def test_cache_is_bounded():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"] * 50}))
    ds._mol_cache.capacity = 4
    for i in range(50):
        assert ds.mol_at(i) is not None
    assert len(ds._mol_cache) == 4


def test_cache_cleared_on_mutation():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))
    ds.mol_at(0)
    assert len(ds._mol_cache) == 1
    ds.filter_by_mask([True, True])
    assert len(ds._mol_cache) == 0


def test_row_ids_are_stable_through_sort_and_filter():
    ds = Dataset(
        pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CCN"], "MW": [46.0, 78.0, 45.0]})
    )
    assert ds.row_ids == [0, 1, 2]
    ds.sort("MW", ascending=False)
    assert ds.row_ids == [1, 0, 2]
    ds.filter_by_mask([True, True, False])
    assert ds.row_ids == [1, 0]


def test_snapshot_carries_no_molecules():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"]}))
    state = ds.snapshot()
    assert len(state) == 4  # df, row_ids, history, provenance
    assert isinstance(state[1], list)


def test_unparseable_row_is_none_not_crash():
    ds = Dataset(pd.DataFrame({"SMILES": ["not_a_smiles", "CCO"]}))
    assert ds.mols[0] is None
    assert ds.mols[1] is not None
