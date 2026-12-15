"""P1.4 — scaffold ops: variants, series summary, R-group decomposition."""

from __future__ import annotations

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset

IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
BENZENE_SUBS = ["c1ccccc1", "Cc1ccccc1", "Clc1ccccc1", "Oc1ccccc1", "Nc1ccccc1"]


def _ds(smiles: list[str]) -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": smiles}), smiles_col="SMILES")


def test_acyclic_has_empty_scaffold():
    ds = _ds(["CCCC", "CCO"])
    REGISTRY.execute("compute_murckoscaffold", ds, {})
    assert ds.df["MurckoScaffold"].tolist() == ["", ""]


def test_scaffold_variants():
    ds = _ds([IBUPROFEN])
    REGISTRY.execute("compute_scaffold_variant", ds, {"scaffold_type": "murcko"})
    REGISTRY.execute("compute_scaffold_variant", ds, {"scaffold_type": "generic_framework"})
    REGISTRY.execute("compute_scaffold_variant", ds, {"scaffold_type": "ring_only"})
    assert ds.df["Scaffold_murcko"].iloc[0] == "c1ccccc1"
    assert ds.df["Scaffold_generic_framework"].iloc[0] == "C1CCCCC1"
    assert ds.df["Scaffold_ring_only"].iloc[0] == "c1ccccc1"


def test_series_summary_counts():
    # 200 molecules: 100 benzenes, 60 cyclohexanes, 40 acyclic.
    smiles = (
        ["Cc1ccccc1C"] * 100
        + ["C1CCCCC1C"] * 60
        + ["CCCC"] * 40
    )
    ds = _ds(smiles)
    REGISTRY.execute("summarize_scaffold_series", ds, {"min_series_size": 2})
    op = ds.history[-1]
    series = {s["scaffold"]: s["count"] for s in op.params["series"]}
    assert series.get("c1ccccc1") == 100
    assert series.get("C1CCCCC1") == 60
    assert "CCCC" not in [s["scaffold"] for s in op.params["series"]]  # acyclic -> empty


def test_rgroup_decompose_contract():
    ds = _ds(["c1ccccc1Cl", "Cc1ccccc1", "c1ccccc1N", "CCCC"])
    original_len = len(ds)
    original_hist = len(ds.history)

    output = REGISTRY.execute("rgroup_decompose", ds, {"core_smarts": "c1ccccc1"})

    # Input untouched.
    assert len(ds) == original_len
    assert len(ds.history) == original_hist

    # 3 matched, 1 unmatched, 0 failed.
    assert len(output) == 3
    op = output.history[-1]
    assert op.params["n_output"] == 3
    assert op.params["n_unmatched"] == 1
    assert op.params["n_failed"] == 0
    assert "Core" in output.df.columns
    assert "R1" in output.df.columns


def test_rgroup_decompose_marked_row_producing():
    op = REGISTRY.get("rgroup_decompose")
    assert op.row_producing is True
