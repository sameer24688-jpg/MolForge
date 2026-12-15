"""P1.1 â€” the salt table is the ground truth for standardization.

Every row must produce the intended canonical SMILES and ``_rdkitai_salt_flag`` token.
Rows marked ``inorganic_only`` keep their original SMILES unchanged and count
as a failure â€” a bare ``[Ca+2]`` record is never emitted.
"""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset

# (input, expected output SMILES, expected _rdkitai_salt_flag)
SALT_TABLE: list[tuple[str, str, str]] = [
    ("[Na+].[O-]c1ccccc1", "Oc1ccccc1", ""),
    ("CC[N+](C)(C)C.Cc1ccc(cc1)S(=O)(=O)[O-]", "CC[N+](C)(C)C", ""),
    ("CCO.Cl", "CCO", ""),
    ("CC(=O)[O-].[Na+]", "CC(=O)O", ""),
    ("[Cl-].C[NH3+]", "CN", ""),
    ("CC(=O)O.NCCO", "NCCO", "mixture:2"),
    ("CCO.c1ccccc1", "c1ccccc1", "mixture:2"),
    ("CCO.c1ccc(Cl)cc1", "Clc1ccccc1", "mixture:2"),
    ("[Mg+2].[Cl-].[Cl-]", "[Mg+2].[Cl-].[Cl-]", "inorganic_only"),
    ("[Cl-].[Cl-].[Ca+2]", "[Cl-].[Cl-].[Ca+2]", "inorganic_only"),
    ("O=S(=O)([O-])c1ccccc1.[K+]", "O=S(=O)(O)c1ccccc1", ""),
    ("CC(=O)[O-].[NH4+]", "CC(=O)O", ""),
    ("c1ccccc1.O", "c1ccccc1", ""),
    ("[K+].[Cl-]", "[K+].[Cl-]", "inorganic_only"),
    ("C[N+](C)(C)C", "C[N+](C)(C)C", ""),
]


@pytest.mark.parametrize("smi,expected,flag", SALT_TABLE)
def test_salt_table_row(smi: str, expected: str, flag: str):
    ds = Dataset(pd.DataFrame({"SMILES": [smi]}), smiles_col="SMILES")
    REGISTRY.execute("strip_salts", ds, {})
    assert ds.df["SMILES"].iloc[0] == expected
    assert ds.df["_rdkitai_salt_flag"].iloc[0] == flag


def test_tosylate_recorded_in_removed_fragments():
    ds = Dataset(
        pd.DataFrame({"SMILES": ["CC[N+](C)(C)C.Cc1ccc(cc1)S(=O)(=O)[O-]"]}),
        smiles_col="SMILES",
    )
    REGISTRY.execute("strip_salts", ds, {})
    assert "Cc1ccc(S(=O)(=O)[O-])cc1" in ds.df["_rdkitai_removed_fragments"].iloc[0]


def test_mixture_removal_recorded():
    ds = Dataset(pd.DataFrame({"SMILES": ["CC(=O)O.NCCO"]}), smiles_col="SMILES")
    REGISTRY.execute("strip_salts", ds, {})
    assert "CC(=O)O" in ds.df["_rdkitai_removed_fragments"].iloc[0]


def test_second_neutral_component_recorded():
    """Regression for the review finding: CCO.c1ccccc1 was collapsed silently."""
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO.c1ccccc1"]}), smiles_col="SMILES")
    REGISTRY.execute("strip_salts", ds, {})
    assert ds.df["_rdkitai_salt_flag"].iloc[0] == "mixture:2"
    assert "CCO" in ds.df["_rdkitai_removed_fragments"].iloc[0]


def test_ion_removal_recorded():
    """Counterions are counted AND named in the removal trail."""
    ds = Dataset(pd.DataFrame({"SMILES": ["[Na+].[O-]c1ccccc1"]}), smiles_col="SMILES")
    REGISTRY.execute("strip_salts", ds, {})
    assert "[Na+]" in ds.df["_rdkitai_removed_fragments"].iloc[0]
    op = ds.history[-1]
    assert op.params["n_salt_removed"] >= 1


def test_neutralize_is_not_a_noop():
    """Regression for defect 19: NeutralizeCharges does not exist."""
    ds = Dataset(pd.DataFrame({"SMILES": ["C[NH3+]"]}), smiles_col="SMILES")
    REGISTRY.execute("neutralize", ds, {})
    assert ds.df["SMILES"].iloc[0] == "CN"
