"""P6.3 — export streams chunk by chunk and never materialises the dataset."""

from __future__ import annotations

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_molecular import write_sdf
from rdkitai.engine.io_tabular import write_csv
from rdkitai.engine.store import ChunkStore

SMILES = ["CCO", "c1ccccc1", "CC(=O)O", "c1ccncc1", "CCN"]


def _dataset(rows: int = 20_000) -> Dataset:
    frame = pd.DataFrame(
        {
            "SMILES": [SMILES[i % len(SMILES)] for i in range(rows)],
            "MW": [46.07 + (i % 11) for i in range(rows)],
        }
    )
    return Dataset.from_store(ChunkStore.from_frame(frame, chunk_rows=1_000))


def test_csv_export_streams_with_one_header(tmp_path):
    ds = _dataset()
    target = tmp_path / "out.csv"

    assert write_csv(ds, target) == len(ds)
    assert ds.out_of_core is True  # export did not materialise the store

    text = target.read_text(encoding="utf-8").splitlines()
    assert text[0] == "SMILES,MW"
    assert len(text) == len(ds) + 1
    assert sum(1 for line in text if line == "SMILES,MW") == 1


def test_csv_export_matches_the_in_memory_equivalent(tmp_path):
    store_ds = _dataset(500)
    memory_ds = store_ds.copy()
    _ = memory_ds.df  # materialise the copy only

    store_path = tmp_path / "store.csv"
    memory_path = tmp_path / "memory.csv"
    write_csv(store_ds, store_path)
    write_csv(memory_ds, memory_path)

    assert store_path.read_text(encoding="utf-8") == memory_path.read_text(
        encoding="utf-8"
    )


def test_sdf_export_streams_and_counts_rows(tmp_path):
    ds = _dataset(1_000)
    target = tmp_path / "out.sdf"

    assert write_sdf(ds, target) == len(ds)
    assert ds.out_of_core is True

    from rdkit import Chem

    supplier = Chem.SDMolSupplier(str(target))
    mols = [mol for mol in supplier if mol is not None]
    assert len(mols) == len(ds)
    assert all(mol.GetNumConformers() == 1 for mol in mols)
    assert mols[0].HasProp("MW")


def test_filter_then_export_keeps_row_count(tmp_path):
    ds = _dataset(5_000)
    REGISTRY.execute("filter_numeric_range", ds, {"column": "MW", "min": 50})
    assert ds.out_of_core is True

    target = tmp_path / "filtered.csv"
    assert write_csv(ds, target) == len(ds)
    table = pd.read_csv(target)
    assert len(table) == len(ds)
    assert (table["MW"].astype(float) >= 50).all()
