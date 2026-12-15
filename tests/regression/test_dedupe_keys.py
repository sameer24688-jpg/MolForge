"""P1.7 — dedupe with configurable key and duplicate groups."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset

_SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from make_test_library import generate_smiles  # noqa: E402

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_REORDERED = "O=C(O)c1ccccc1OC(=O)C"
CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"


def _ds(smiles: list[str]) -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": smiles}), smiles_col="SMILES")


def test_canonical_smiles_and_inchikey_agree():
    smiles = [ASPIRIN, CAFFEINE, ASPIRIN_REORDERED, "CCO"]
    ds1 = _ds(smiles)
    REGISTRY.execute("dedupe", ds1, {"key": "canonical_smiles"})
    ds2 = _ds(smiles)
    REGISTRY.execute("dedupe", ds2, {"key": "inchikey"})
    assert ds1.df["SMILES"].tolist() == ds2.df["SMILES"].tolist()
    assert len(ds1) == 3  # aspirin deduped (reordered), CCO and caffeine kept


def test_duplicate_groups_recoverable_from_history():
    from rdkit import Chem

    ds = _ds([ASPIRIN, CAFFEINE, ASPIRIN_REORDERED, "CCO", CAFFEINE])
    REGISTRY.execute("dedupe", ds, {"key": "canonical_smiles"})
    op = ds.history[-1]
    groups = op.params["duplicate_groups"]
    assert len(groups) == 2
    by_key = {g["key"]: g for g in groups}
    aspirin_key = Chem.MolToSmiles(Chem.MolFromSmiles(ASPIRIN), canonical=True)
    caffeine_key = Chem.MolToSmiles(Chem.MolFromSmiles(CAFFEINE), canonical=True)
    assert by_key[aspirin_key]["representative_row"] == 0
    assert by_key[aspirin_key]["rows"] == [0, 2]
    assert by_key[caffeine_key]["rows"] == [1, 4]
    assert all("group_id" in g for g in groups)


def test_scaffold_key_groups_same_scaffold():
    # All four share the benzene scaffold; acyclic molecules are never deduped.
    ds = _ds(["Cc1ccccc1", "Clc1ccccc1", "Oc1ccccc1", "CCCC", "CCCCC"])
    REGISTRY.execute("dedupe", ds, {"key": "scaffold"})
    # one benzene representative + two acyclic kept (empty scaffold is skipped)
    assert len(ds) == 3


def test_dedupe_100k_within_budget():
    ds = _ds(generate_smiles(100_000))
    start = time.perf_counter()
    REGISTRY.execute("dedupe", ds, {})
    elapsed = time.perf_counter() - start
    assert len(ds) < 100_000
    assert elapsed < 60.0


def test_dedupe_deterministic():
    smiles = generate_smiles(5_000)
    ds1 = _ds(smiles)
    ds2 = _ds(smiles)
    REGISTRY.execute("dedupe", ds1, {"key": "canonical_smiles"})
    REGISTRY.execute("dedupe", ds2, {"key": "canonical_smiles"})
    assert ds1.df["SMILES"].tolist() == ds2.df["SMILES"].tolist()
