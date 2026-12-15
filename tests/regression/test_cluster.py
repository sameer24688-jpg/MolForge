"""P1.5 — diversity picking and clustering."""

from __future__ import annotations

# Library generator lives under scripts/ (not a package).
import sys as _sys
from pathlib import Path

import pandas as pd
import pytest
from rdkit import Chem, DataStructs
from rdkit.ML.Cluster import Butina

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset

_SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(_SCRIPTS) not in _sys.path:
    _sys.path.insert(0, str(_SCRIPTS))
from make_test_library import generate_smiles  # noqa: E402


def _ds(smiles: list[str]) -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": smiles}), smiles_col="SMILES")


def _morgan_fp(smiles: str):
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return gen.GetFingerprint(Chem.MolFromSmiles(smiles))


def test_diversity_pick_returns_exactly_n_rows():
    ds = _ds(generate_smiles(10_000))
    REGISTRY.execute("diversity_pick", ds, {"n": 20})
    assert len(ds) == 20
    op = ds.history[-1]
    assert op.params["n"] == 20


def test_cluster_butina_matches_reference():
    smiles = generate_smiles(1_000)
    ds = _ds(smiles)
    REGISTRY.execute("cluster_butina", ds, {"cutoff": 0.3})
    got = ds.df["Cluster"].tolist()

    # Independent RDKit reference: same fingerprints, same Butina call.
    fps = [_morgan_fp(s) for s in smiles]
    dists = []
    for i in range(len(fps)):
        for j in range(i):
            dists.append(1 - DataStructs.TanimotoSimilarity(fps[i], fps[j]))
    clusters = Butina.ClusterData(dists, len(fps), 0.3, isDistData=True, reordering=False)
    expected = [-1] * len(fps)
    for cluster_id, members in enumerate(clusters):
        for member in members:
            expected[int(member)] = cluster_id

    assert got == expected


def test_cluster_butina_capped(monkeypatch):
    from rdkitai.core.config import get_config

    monkeypatch.setattr(get_config(), "cluster_max_rows", 10)
    ds = _ds(generate_smiles(20))
    with pytest.raises(ValueError, match="cluster_max_rows"):
        REGISTRY.execute("cluster_butina", ds, {})


def test_cluster_leader_assigns_every_row():
    ds = _ds(generate_smiles(1_000))
    REGISTRY.execute("cluster_leader", ds, {"cutoff": 0.3})
    ids = ds.df["Cluster"].tolist()
    assert len(ids) == 1_000
    assert min(ids) == 0
    assert max(ids) < len(set(ids))
    op = ds.history[-1]
    assert "fingerprint_spec" in op.params


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_cluster_leader_500k():
    ds = _ds(generate_smiles(500_000))
    REGISTRY.execute("cluster_leader", ds, {"cutoff": 0.3})
    assert "Cluster" in ds.df.columns
    assert len(ds) == 500_000
