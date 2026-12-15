"""P1.6 — descriptor columns use nullable dtypes; missing values are pd.NA."""

from __future__ import annotations

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset


def test_missing_value_is_pd_na_not_string():
    # "not_a_smiles" parses to None, so every descriptor is missing.
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "not_a_smiles_xyz"]}), smiles_col="SMILES")
    REGISTRY.execute("compute_mw", ds, {})
    missing = ds.df["MW"].iloc[1]
    assert missing is pd.NA


def test_numeric_descriptor_is_nullable_float():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"]}), smiles_col="SMILES")
    REGISTRY.execute("compute_mw", ds, {})
    assert isinstance(ds.df["MW"].dtype, pd.Float64Dtype)


def test_string_descriptor_is_nullable_string():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"]}), smiles_col="SMILES")
    REGISTRY.execute("compute_formula", ds, {})
    assert isinstance(ds.df["Formula"].dtype, pd.StringDtype)


def test_acyclic_scaffold_is_empty_not_missing():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCCC"]}), smiles_col="SMILES")
    REGISTRY.execute("compute_murckoscaffold", ds, {})
    assert ds.df["MurckoScaffold"].iloc[0] == ""
    assert not pd.isna(ds.df["MurckoScaffold"].iloc[0])
