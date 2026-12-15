"""P7.1 — the FPSim2 index returns the same hit set as brute force."""

from __future__ import annotations

import numpy as np
import pytest

from rdkitai.engine.fp import capabilities as caps
from rdkitai.engine.fp.backends import fpsim2_cpu, rdkit_cpu
from rdkitai.engine.fp.routing import FPSIM2_CPU, choose_backend, similarity_vector
from rdkitai.engine.fp.spec import FingerprintSpec
from rdkitai.engine.fp.store import FingerprintCSR, fp_store, tanimoto_similarities
from rdkitai.engine.molecules import mol_from_smiles

pytestmark = pytest.mark.skipif(
    not fpsim2_cpu.available(), reason="optional dependency not installed: fpsim2 (P7)"
)

ROWS = 2_000


def _library() -> list[str]:
    from scripts.make_test_library import DEFAULT_SEED, generate_smiles

    return generate_smiles(ROWS, DEFAULT_SEED)


def _csr(smiles: list[str], spec: FingerprintSpec, uid: str) -> FingerprintCSR:
    rows = rdkit_cpu.compute_smiles(smiles, spec)
    indptr = [0]
    indices: list[int] = []
    for idx, _values in rows:
        indptr.append(indptr[-1] + len(idx))
        indices.extend(idx)
    csr = FingerprintCSR(
        n_rows=len(rows),
        indptr=np.asarray(indptr, dtype=np.int64),
        indices=np.asarray(indices, dtype=np.int64),
        values=None,
    )
    fp_store._data[(uid, spec.hash())] = csr
    return csr


@pytest.fixture(scope="module")
def equivalence():
    from rdkitai.core.config import get_config

    config = get_config()
    saved = config.index_row_threshold
    config.index_row_threshold = 1_000
    try:
        smiles = _library()
        spec = FingerprintSpec()
        uid = "fpsim2-equivalence"
        _csr(smiles, spec, uid)
        query_bits = rdkit_cpu.fingerprint(mol_from_smiles("CCO"), spec)[0]
        brute = tanimoto_similarities(uid, spec.hash(), query_bits)
        record = caps.Capabilities(
            cpu_count=4,
            fpsim2_available=True,
            cupy_available=False,
            cuda_available=False,
            backends={"rdkit_cpu": True, "fpsim2_cpu": True, "fpsim2_cuda": False},
        )
        yield smiles, spec, uid, brute, query_bits, record
    finally:
        config.index_row_threshold = saved


def test_routing_uses_the_index_above_the_threshold(equivalence):
    _smiles, spec, _uid, _brute, _bits, record = equivalence
    choice = choose_backend(
        ROWS, spec, capabilities=record, index_row_threshold=1_000
    )
    assert choice.backend == FPSIM2_CPU
    assert choice.indexed is True
    assert choice.device == "cpu"


def test_routing_rejects_unsupported_fingerprints(equivalence):
    _smiles, _spec, _uid, _brute, _bits, record = equivalence
    for spec in (
        FingerprintSpec(count=True),
        FingerprintSpec(sparse=True),
        FingerprintSpec(use_features=True),
        FingerprintSpec(family="maccs", n_bits=167),
    ):
        choice = choose_backend(
            ROWS, spec, capabilities=record, index_row_threshold=1_000
        )
        assert choice.backend != FPSIM2_CPU
        assert "brute force" in choice.reason


def test_threshold_zero_hit_set_matches_brute_force(equivalence):
    smiles, spec, uid, brute, bits, record = equivalence
    vector, choice = similarity_vector(
        smiles,
        spec,
        "CCO",
        bits,
        dataset_uid=uid,
        smiles_digest=fpsim2_cpu.smiles_digest_of(smiles),
        brute_force=lambda: brute,
    )
    assert choice.backend == FPSIM2_CPU
    assert set(range(len(smiles))) == {i for i, s in enumerate(vector) if s >= 0.0}
    assert max(abs(a - b) for a, b in zip(brute, vector, strict=True)) < 1e-6


def test_threshold_hit_sets_match(equivalence):
    smiles, spec, uid, brute, bits, record = equivalence
    vector, _choice = similarity_vector(
        smiles,
        spec,
        "CCO",
        bits,
        dataset_uid=uid,
        smiles_digest=fpsim2_cpu.smiles_digest_of(smiles),
        brute_force=lambda: brute,
    )
    for threshold in (0.3, 0.7, 0.95):
        expected = {i for i, score in enumerate(brute) if score >= threshold}
        actual = {i for i, score in enumerate(vector) if score >= threshold}
        assert expected == actual, threshold


def test_unsupported_spec_queries_are_not_indexed(equivalence):
    smiles, _spec, uid, _brute, bits, record = equivalence
    count_spec = FingerprintSpec(count=True)
    from rdkitai.engine.fp.backends import rdkit_cpu as cpu_backend

    rows = cpu_backend.compute_smiles(smiles, count_spec)
    indptr = [0]
    indices: list[int] = []
    values: list[int] = []
    for idx, vals in rows:
        indptr.append(indptr[-1] + len(idx))
        indices.extend(idx)
        if vals:
            values.extend(vals)
    fp_store._data[(uid, count_spec.hash())] = FingerprintCSR(
        len(rows),
        np.asarray(indptr, dtype=np.int64),
        np.asarray(indices, dtype=np.int64),
        np.asarray(values, dtype=np.int32) if values else None,
    )
    query_bits = cpu_backend.fingerprint(mol_from_smiles("CCO"), count_spec)[0]
    brute = tanimoto_similarities(uid, count_spec.hash(), query_bits)

    vector, choice = similarity_vector(
        smiles,
        count_spec,
        "CCO",
        query_bits,
        dataset_uid=uid,
        smiles_digest=fpsim2_cpu.smiles_digest_of(smiles),
        brute_force=lambda: brute,
    )
    assert choice.indexed is False
    assert choice.backend != FPSIM2_CPU
    assert "unsupported by index" in choice.reason
    assert vector == pytest.approx(brute)
