"""Tests for engine.dataset."""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine.dataset import Dataset


class TestConstruction:
    def test_empty_dataset(self):
        ds = Dataset()
        assert len(ds) == 0
        assert len(ds.mols) == 0
        assert ds.df.empty

    def test_from_dataframe_with_smiles(self):
        df = pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CC(=O)O"]})
        ds = Dataset(df)
        assert len(ds) == 3
        assert len(ds.mols) == 3
        assert ds.mols[0] is not None  # CCO parses
        assert ds.mols[1] is not None  # benzene parses

    def test_from_dataframe_with_mols(self):
        from rdkit import Chem

        mols = [Chem.MolFromSmiles(s) for s in ["CCO", "c1ccccc1"]]
        df = pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"], "MW": [46.07, 78.11]})
        ds = Dataset(df, mols=mols)
        assert len(ds) == 2
        assert ds.mols[0] is not None

    def test_mols_mismatch_raises(self):
        df = pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]})
        with pytest.raises(ValueError, match="Mols list length"):
            Dataset(df, mols=[])


class TestProvenance:
    def test_set_and_read_provenance(self):
        ds = Dataset()
        ds.set_provenance(source="test.smi", format="SMILES")
        assert ds.provenance == {"source": "test.smi", "format": "SMILES"}


class TestHistory:
    def test_history_starts_empty(self):
        ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "CN"]}))
        assert len(ds.history) == 0

    def test_history_append_only_via_copy(self):
        ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CC(=O)O"]}))
        ds.filter_by_mask([True, False, True], name="keep_rows")
        assert len(ds.history) == 1
        assert ds.history[0].name == "keep_rows"
        assert ds.history[0].n_before == 3
        assert ds.history[0].n_after == 2

    def test_add_column_records_history(self):
        ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "CN"]}))
        ds.add_column("MW", [46.07, 31.06])
        assert len(ds.history) == 1
        assert ds.history[0].params["column"] == "MW"


class TestCopy:
    def test_copy_is_independent(self):
        df = pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]})
        ds = Dataset(df)
        ds2 = ds.copy()
        ds2.filter_by_mask([True, False])
        assert len(ds) == 2  # original unchanged
        assert len(ds2) == 1


class TestRoundTrip100:
    def test_construct_100_molecules(self):
        """Construct, copy, and verify 100 molecules."""
        smiles_list = ["CCO", "c1ccccc1"] * 50  # 100 rows
        df = pd.DataFrame({"SMILES": smiles_list})
        ds = Dataset(df)
        assert len(ds) == 100
        assert all(m is not None for m in ds.mols)

        ds2 = ds.copy()
        assert len(ds2) == 100

        # Filter and verify history
        mask = [i % 2 == 0 for i in range(100)]
        ds2.filter_by_mask(mask, name="evens_only")
        assert len(ds2) == 50
        assert len(ds2.history) == 1
        assert ds2.history[0].name == "evens_only"
