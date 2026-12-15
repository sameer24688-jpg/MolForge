"""P6.1 — the same ops produce the same results in memory and out of core.

Parametrised over eight representative operations: descriptor accumulation,
logD, a numeric filter, an SMARTS rule set, validity filtering, sort, dedupe
(which uses molecules) and similarity search (which uses the FP sidecar).
"""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.store import ChunkStore

MOLECULES = [
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "c1ccncc1",
    "COc1ccccc1",
    "CCN(CC)CC",
    "OC(=O)c1ccccc1O",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "[Na+].[O-]c1ccccc1",
    "CC(=O)[O-].[Na+]",
    "NCCc1ccc(O)c(O)c1",
    "Clc1ccccc1",
    "CC(=O)Nc1ccc(O)cc1",
    "C1CCCCC1",
    "not-a-smiles",
    "O=C(O)c1ccccc1N",
    "CC(C)O",
]


def _frame(rows: int = 120) -> pd.DataFrame:
    return pd.DataFrame(
        {"SMILES": [MOLECULES[i % len(MOLECULES)] for i in range(rows)]}
    )


def _in_memory() -> Dataset:
    return Dataset(_frame())


def _out_of_core() -> Dataset:
    return Dataset.from_store(ChunkStore.from_frame(_frame(), chunk_rows=13))


OPS = [
    ("compute_mw", {}),
    ("compute_logd", {"pH": [7.4]}),
    ("filter_numeric_range", {"column": "MW", "min": 40, "max": 400}),
    ("filter_lipinski", {}),
    ("filter_valid", {}),
    ("sort", {"columns": "MW", "ascending": False}),
    ("dedupe", {"key": "canonical_smiles"}),
    ("similarity_search", {"query": "CCO"}),
]


def _run(dataset: Dataset, sequence: list[tuple[str, dict]]) -> Dataset:
    for name, params in sequence:
        REGISTRY.execute(name, dataset, params)
    return dataset


@pytest.mark.parametrize(("name", "params"), OPS, ids=[op for op, _ in OPS])
def test_op_parity(name, params):
    """The exit test: same rows, same columns, same values in both modes."""
    needs_mw = name in ("filter_numeric_range", "sort")
    sequence = ([("compute_mw", {})] if needs_mw else []) + [(name, params)]
    memory = _run(_in_memory(), sequence)
    store = _run(_out_of_core(), sequence)

    assert list(store.history)[-1].name == list(memory.history)[-1].name
    assert len(store) == len(memory)
    assert store.row_ids == memory.row_ids
    assert set(store.columns) == set(memory.columns)

    left = _normalise(memory.df[memory.columns].reset_index(drop=True))
    right = _normalise(store.df[store.columns].reset_index(drop=True))
    pd.testing.assert_frame_equal(
        left.sort_index(axis=1),
        right.sort_index(axis=1),
        check_dtype=False,
        rtol=1e-9,
    )


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Treat ``<NA>`` and ``NaN`` as the same missing value."""
    return frame.apply(lambda series: series.astype(object).where(series.notna(), None))


def test_store_backed_mutations_keep_history_and_row_ids_aligned():
    ds = _out_of_core()
    REGISTRY.execute("compute_mw", ds, {})
    REGISTRY.execute("filter_numeric_range", ds, {"column": "MW", "min": 100})
    REGISTRY.execute("sort", ds, {"columns": "MW", "ascending": True})

    assert ds.out_of_core is True
    assert [op.name for op in ds.history] == [
        "compute_mw",
        "filter_numeric_range",
        "sort",
    ]
    # Row ids travel with the rows: MW is ascending in row-id order.
    values = ds.column("MW").tolist()
    assert values == sorted(values)


def test_column_added_after_a_filter_aligns_with_the_kept_rows():
    """A column written over a selection must land on the right molecules."""
    ds = _out_of_core()
    REGISTRY.execute("compute_mw", ds, {})
    REGISTRY.execute("filter_numeric_range", ds, {"column": "MW", "min": 100})
    assert ds.out_of_core is True

    kept = ds.smiles_list()
    assert 0 < len(kept) < len(MOLECULES) * 7
    REGISTRY.execute("compute_tpsa", ds, {})

    tpsa = ds.column("TPSA")
    assert len(tpsa) == len(kept)
    assert bool(tpsa.notna().all())

    # Recomputing in memory from the same SMILES gives the same values.
    reference = Dataset(pd.DataFrame({"SMILES": kept}))
    REGISTRY.execute("compute_tpsa", reference, {})
    assert tpsa.tolist() == reference.column("TPSA").tolist()


def test_undo_restores_the_previous_generation():
    ds = _out_of_core()
    before = ds.snapshot()
    REGISTRY.execute("compute_mw", ds, {})
    assert "MW" in ds.columns

    ds.__setstate_from_snapshot__(before)
    assert "MW" not in ds.columns
    assert ds.out_of_core is True
    assert ds.row_ids == before[1]
