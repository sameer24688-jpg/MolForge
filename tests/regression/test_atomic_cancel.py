"""P2.6 — transactional operations (invariant I14).

An op runs against a clone: cancellation at 40 % of a 100k-row descriptor run,
or any handler exception, leaves the caller's DataFrame, row ids, history and
column set byte-identical.
"""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset, Operation
from rdkitai.engine.executor import (
    CancelledError,
    set_cancel_predicate,
    set_progress_callback,
)
from rdkitai.engine.transaction import run_atomic

ROWS = 100_000


def _dataset(rows: int = ROWS) -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": ["CCO"] * rows}))


def _assert_unchanged(ds: Dataset, state: tuple) -> None:
    df, row_ids, history, _provenance = state
    assert ds.df.equals(df)
    assert ds.row_ids == row_ids
    assert ds.history == history
    assert list(ds.df.columns) == list(df.columns)
    assert ds.smiles_list() == df["SMILES"].tolist()


def test_cancel_at_40_percent_leaves_dataset_unchanged():
    ds = _dataset()
    before = ds.snapshot()
    columns_before = list(ds.df.columns)
    progress = {"stop": False}

    def on_progress(pct: int) -> None:
        if pct >= 40:
            progress["stop"] = True

    set_cancel_predicate(lambda: progress["stop"])
    set_progress_callback(on_progress)
    try:
        with pytest.raises(CancelledError):
            REGISTRY.execute("compute_mw", ds, {})
    finally:
        set_cancel_predicate(None)
        set_progress_callback(None)

    _assert_unchanged(ds, before)
    assert list(ds.df.columns) == columns_before
    assert len(ds) == ROWS
    assert all(mol is not None for mol in ds.mols)


def test_handler_exception_rolls_back_partial_mutation():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CC(=O)O"]}))
    before = ds.snapshot()

    def mutate_then_fail(working: Dataset, _params: dict) -> Dataset:
        working.add_column("BROKEN", [1, 2, 3], record=False)
        working._history.append(Operation("boom", {"partial": True}, 3, 3))
        raise RuntimeError("injected failure")

    with pytest.raises(RuntimeError, match="injected failure"):
        run_atomic(ds, mutate_then_fail, {})

    _assert_unchanged(ds, before)
    assert "BROKEN" not in ds.df.columns


def test_successful_op_commits_once():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"]}))
    REGISTRY.execute("compute_mw", ds, {})
    assert len(ds.history) == 1
    assert ds.history[0].name == "compute_mw"
    assert "MW" in ds.df.columns
