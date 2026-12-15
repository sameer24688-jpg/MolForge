"""Store row ids: implicit ids must not be rewritten on every append.

Before this change every ``append_rows`` flush copied the full ``row_ids.npy``
into a new generation, so writing N rows in chunks of C wrote on the order of
N^2 / C ids to disk (a 1 M-row load at 10 k chunks produced 370 MB of ids).
Implicit ids (0..n-1) are now derived, never stored, unless the caller supplies
ids explicitly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rdkitai.engine.store import ChunkStore


def _frame(rows: int) -> pd.DataFrame:
    return pd.DataFrame({"SMILES": ["CCO"] * rows, "n": list(range(rows))})


def test_implicit_ids_are_not_written_to_disk(tmp_path):
    store = ChunkStore.from_frame(_frame(10), root=tmp_path / "s", chunk_rows=4)
    gen_dir = store.root / f"gen-{store.generation:04d}"

    assert not (gen_dir / "row_ids.npy").exists()
    assert store.row_ids.tolist() == list(range(10))


def test_appends_do_not_grow_the_row_id_files(tmp_path):
    store = ChunkStore.from_frame(_frame(5), root=tmp_path / "s", chunk_rows=5)
    for _ in range(20):
        store = store.append_rows(_frame(5))

    assert store.total_rows == 105
    assert store.row_ids.tolist() == list(range(105))
    stored = list(store.root.glob("gen-*/row_ids.npy"))
    assert stored == []


def test_explicit_ids_are_kept_through_appends(tmp_path):
    store = ChunkStore.from_frame(
        _frame(4), root=tmp_path / "s", row_ids=[10, 20, 30, 40], chunk_rows=2
    )
    store = store.append_rows(_frame(2))

    assert store.row_ids.tolist() == [10, 20, 30, 40, 4, 5]
    reopened = ChunkStore.open(store.root, store.generation)
    assert reopened.row_ids.tolist() == [10, 20, 30, 40, 4, 5]


def test_implicit_store_reopens_with_the_same_ids(tmp_path):
    store = ChunkStore.from_frame(_frame(7), root=tmp_path / "s", chunk_rows=3)
    store = store.append_rows(_frame(3))

    reopened = ChunkStore.open(store.root)
    assert reopened.row_ids.tolist() == list(range(10))
    assert reopened.column("n").tolist() == list(range(7)) + list(range(3))


def test_selection_keeps_implicit_ids_aligned(tmp_path):
    store = ChunkStore.from_frame(_frame(6), root=tmp_path / "s", chunk_rows=2)
    selected = store.select(np.array([5, 0, 3], dtype=np.int64))

    assert selected.n_rows == 3
    assert selected.column("n").tolist() == [5, 0, 3]
    assert selected.row_ids[selected._output_indices()].tolist() == [5, 0, 3]
