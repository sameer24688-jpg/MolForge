"""CSR sidecar store for fingerprint vectors.

Fingerprints are keyed by ``(dataset_uid, spec_hash)`` and stored in
compressed-sparse-row form. The store is invalidated when a dataset is
filtered, reordered, transformed, or restored by undo — fingerprint vectors
never enter the DataFrame (decision D7) and never leave the machine
(invariant I8).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FingerprintCSR:
    """Compressed sparse row representation of a fingerprint matrix."""

    n_rows: int
    indptr: np.ndarray
    indices: np.ndarray
    values: np.ndarray | None


class FingerprintStore:
    """In-memory sidecar keyed by (dataset_uid, spec_hash)."""

    def __init__(self) -> None:
        self._data: dict[tuple[str, str], FingerprintCSR] = {}

    def put(
        self,
        dataset_uid: str,
        spec_hash: str,
        rows: list[tuple[list[int], list[int] | None]],
    ) -> FingerprintCSR:
        indptr = [0]
        indices: list[int] = []
        values: list[int] = []
        for idx, vals in rows:
            indptr.append(indptr[-1] + len(idx))
            indices.extend(idx)
            if vals is not None:
                values.extend(vals)
        csr = FingerprintCSR(
            n_rows=len(rows),
            indptr=np.asarray(indptr, dtype=np.int64),
            indices=np.asarray(indices, dtype=np.int64),
            values=np.asarray(values, dtype=np.int32) if values else None,
        )
        self._data[(dataset_uid, spec_hash)] = csr
        return csr

    def get(self, dataset_uid: str, spec_hash: str) -> FingerprintCSR | None:
        return self._data.get((dataset_uid, spec_hash))

    def invalidate(self, dataset_uid: str) -> None:
        for key in [k for k in self._data if k[0] == dataset_uid]:
            del self._data[key]

    def clear(self) -> None:
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


#: Module-level singleton — the sidecar for the whole process.
fp_store = FingerprintStore()


def tanimoto_similarities(
    dataset_uid: str,
    spec_hash: str,
    query_indices: list[int],
) -> list[float]:
    """Tanimoto of a binary query against every row of a cached fingerprint set."""
    csr = fp_store.get(dataset_uid, spec_hash)
    if csr is None:
        raise KeyError(f"no cached fingerprints for ({dataset_uid[:8]}…, {spec_hash[:8]}…)")
    q = set(query_indices)
    sims: list[float] = []
    for i in range(csr.n_rows):
        row = csr.indices[csr.indptr[i] : csr.indptr[i + 1]].tolist()
        inter = len(q.intersection(row))
        union = len(q) + len(row) - inter
        sims.append(inter / union if union else 0.0)
    return sims
