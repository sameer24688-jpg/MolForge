"""P1.3 — fingerprint core: parity, caching, provenance, export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.fp.backends import rdkit_cpu
from rdkitai.engine.fp.spec import FingerprintSpec

SMILES = ["CCO", "c1ccccc1", "CC(=O)O", "CCN(CC)CC", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"]


def _old_morgan_similarity(ds: Dataset, query_smi: str) -> list[float | None]:
    query = Chem.MolFromSmiles(query_smi)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    qfp = gen.GetFingerprint(query)
    out = []
    for m in ds.mols:
        if m is None:
            out.append(None)
        else:
            out.append(DataStructs.TanimotoSimilarity(qfp, gen.GetFingerprint(m)))
    return out


def test_similarity_matches_previous_implementation():
    ds = Dataset(pd.DataFrame({"SMILES": SMILES}), smiles_col="SMILES")
    REGISTRY.execute("similarity_search", ds, {"query": "CCO"})
    new_vals = ds.df["Similarity"].tolist()
    old_vals = _old_morgan_similarity(ds, "CCO")
    assert all(
        (a is None and b is None) or abs(a - b) < 1e-9
        for a, b in zip(old_vals, new_vals, strict=True)
    )


def test_second_query_computes_zero_fingerprints():
    ds = Dataset(pd.DataFrame({"SMILES": SMILES}), smiles_col="SMILES")
    before = rdkit_cpu.FINGERPRINTS_COMPUTED
    REGISTRY.execute("similarity_search", ds, {"query": "CCO"})
    first = rdkit_cpu.FINGERPRINTS_COMPUTED - before
    REGISTRY.execute("similarity_search", ds, {"query": "CCO", "column": "Sim2"})
    second = rdkit_cpu.FINGERPRINTS_COMPUTED - before - first
    assert first == len(SMILES)
    assert second == 0


def test_fingerprint_spec_recorded_in_history():
    ds = Dataset(pd.DataFrame({"SMILES": SMILES}), smiles_col="SMILES")
    REGISTRY.execute("compute_fingerprint", ds, {})
    op = ds.history[-1]
    assert op.name == "compute_fingerprint"
    spec = FingerprintSpec.from_dict(op.params["fingerprint_spec"])
    assert spec == FingerprintSpec()  # default ECFP4-2048
    assert op.params["spec_hash"] == spec.hash()


def test_fingerprint_spec_emitted_by_pipeline(tmp_path: Path):
    from rdkitai.engine.io_molecular import read_smiles
    from rdkitai.project.script_export import export_pipeline

    src = tmp_path / "in.smi"
    src.write_text("\n".join(SMILES) + "\n", encoding="utf-8")
    ds = read_smiles(src).dataset
    REGISTRY.execute("compute_fingerprint", ds, {})
    script = export_pipeline(ds, tmp_path / "out.csv", input_path=src)
    text = script.read_text(encoding="utf-8")
    assert "fingerprint_spec" in text
    assert "spec_hash" in text
