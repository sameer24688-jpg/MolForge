"""P0.2 — the app must work with no Convertia present.

CDXML is read/written natively through RDKit, ``compute_properties`` uses
native descriptors with numeric dtypes, and importing the engine never raises
even when no Convertia checkout can be resolved.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_chemdraw import read_cdx, read_cdxml, write_cdxml
from rdkitai.engine.registry import REGISTRY


def test_import_engine_without_convertia():
    """Importing ``rdkitai.engine`` succeeds with no usable Convertia path."""
    env = dict(os.environ)
    env["CONVERTIA_PATH"] = os.path.join("Z:", "nonexistent", "convertia")
    code = "import rdkitai.engine; print('imported')"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr


def test_cdxml_roundtrip_native(tmp_path: Path):
    ds = Dataset(
        pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CC(=O)O"]}), smiles_col="SMILES"
    )
    out = tmp_path / "out.cdxml"
    assert write_cdxml(ds, out) == 3
    result = read_cdxml(out)
    assert result.n_loaded == 3
    assert result.dataset.df["SMILES"].tolist() == ["CCO", "c1ccccc1", "CC(=O)O"]


def test_compute_properties_numeric_dtypes():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}), smiles_col="SMILES")
    REGISTRY.execute("compute_properties", ds, {})
    numeric_cols = [
        "MolecularWeight",
        "CLogP",
        "TPSA",
        "NumHAcceptors",
        "NumHDonors",
        "NumRotatableBonds",
        "NumHeavyAtoms",
        "NumStereoCenters",
    ]
    for col in numeric_cols:
        assert pd.api.types.is_numeric_dtype(ds.df[col]), f"{col} is not numeric"


def test_read_cdx_raises_without_convertia(monkeypatch):
    monkeypatch.setattr("rdkitai.engine.io_chemdraw._check_openbabel", lambda: True)
    monkeypatch.setattr("rdkitai.core.paths.detect_convertia", lambda: None)
    with pytest.raises(RuntimeError, match="Convertia"):
        read_cdx("whatever.cdx")


def test_resolve_convertia_raises_when_absent(monkeypatch):
    from rdkitai.core.paths import resolve_convertia_path

    monkeypatch.setattr("rdkitai.core.paths._candidate_convertia_roots", lambda: [])
    with pytest.raises(RuntimeError, match="Convertia"):
        resolve_convertia_path()


def test_convertia_available_is_bool():
    from rdkitai.core.paths import CONVERTIA_AVAILABLE

    assert isinstance(CONVERTIA_AVAILABLE, bool)
