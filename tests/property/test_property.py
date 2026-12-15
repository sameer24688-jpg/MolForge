"""Property-based tests (BUILD_PLAN §6.5)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rdkitai.engine.dataset import Dataset, Operation
from rdkitai.engine.transaction import run_atomic
from rdkitai.project.config_io import read_config, write_config


@given(st.lists(st.text(min_size=1, max_size=20), min_size=0, max_size=20))
def test_smiles_parse_canonicalize_stable(smiles_list):
    """Parsing + canonicalizing any random string never crashes."""
    from rdkit import Chem

    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            canon = Chem.MolToSmiles(mol, canonical=True)
            mol2 = Chem.MolFromSmiles(canon)
            assert mol2 is not None


_SAFE_KEY_CHARS = st.characters(
    min_codepoint=0x20,
    max_codepoint=0x7E,
    blacklist_characters="\x00\n\\",
)


@st.composite
def _safe_keys(draw):
    return draw(st.text(min_size=1, max_size=10, alphabet=_SAFE_KEY_CHARS))


@settings(deadline=None)
@given(
    st.dictionaries(
        _safe_keys(),
        st.integers(),
        min_size=0,
        max_size=10,
    )
)
def test_config_roundtrip(data):
    """JSON/YAML/TOML round-trip preserves the data exactly."""
    with tempfile.TemporaryDirectory() as tmp:
        for ext in (".json", ".yaml", ".toml"):
            p = Path(tmp) / f"c{ext}"
            write_config(p, data)
            assert read_config(p) == data


@given(st.lists(st.text(min_size=1, max_size=20), min_size=0, max_size=20))
def test_column_names_with_unicode_and_delimiters(names):
    """Dataset construction never crashes on hostile column names."""
    names = [n for n in names if n]
    if not names:
        return
    df = pd.DataFrame({n: ["x"] for n in names})
    ds = Dataset(df)
    assert len(ds) == 1


@given(
    st.lists(
        st.sampled_from(["CCO", "c1ccccc1", "CC(=O)O", "not-a-smiles"]),
        min_size=0,
        max_size=20,
    )
)
def test_atomic_rollback(smiles_list):
    """I14: a handler that mutates then raises leaves the dataset unchanged."""
    ds = Dataset(pd.DataFrame({"SMILES": smiles_list}))
    before = ds.snapshot()

    def mutate_then_fail(working: Dataset, _params: dict) -> Dataset:
        working.add_column("BROKEN", list(range(len(working))), record=False)
        working._history.append(Operation("boom", {}, len(working), len(working)))
        raise RuntimeError("injected")

    with pytest.raises(RuntimeError):
        run_atomic(ds, mutate_then_fail, {})

    assert ds.df.equals(before[0])
    assert ds.row_ids == before[1]
    assert ds.history == before[2]
    assert "BROKEN" not in ds.df.columns
