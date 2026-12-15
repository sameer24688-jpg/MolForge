"""P1.1 — history audit for the standardization transform.

The ``strip_salts`` history entry carries the summary counts
``{n_salt_removed, n_mixture, n_inorganic, n_failed}`` plus per-row removed
fragments capped at the report limit.
"""

from __future__ import annotations

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset

_SMILES = [
    "[Na+].[O-]c1ccccc1",  # salt removed + neutralized
    "CC(=O)O.NCCO",  # mixture, acetic acid dropped
    "[Mg+2].[Cl-].[Cl-]",  # inorganic_only, failed
    "C[N+](C)(C)C",  # unchanged quaternary N
    "CCO.Cl",  # simple salt
]


def test_history_summary_counts():
    ds = Dataset(pd.DataFrame({"SMILES": _SMILES}), smiles_col="SMILES")
    REGISTRY.execute("strip_salts", ds, {})
    op = ds.history[-1]
    assert op.name == "strip_salts"
    assert op.params["n_salt_removed"] == 3  # rows 0, 1, 4
    assert op.params["n_mixture"] == 1  # row 1
    assert op.params["n_inorganic"] == 1  # row 2
    assert op.params["n_failed"] == 1  # row 2


def test_history_records_per_row_removals():
    ds = Dataset(pd.DataFrame({"SMILES": _SMILES}), smiles_col="SMILES")
    REGISTRY.execute("strip_salts", ds, {})
    op = ds.history[-1]
    removed = {r["row"]: r["removed"] for r in op.params["removed"]}
    assert removed[1] == ["CC(=O)O"]
    assert removed[2] == []  # inorganic, nothing recorded
    assert removed[0] == ["[Na+]"]  # counterions are named, not just counted
