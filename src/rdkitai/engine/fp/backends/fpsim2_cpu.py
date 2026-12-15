"""FPSim2 CPU similarity backend (P7.1, optional extra).

FPSim2 indexes **binary, folded** fingerprints only, so the routing rule is
narrow on purpose: count, sparse, feature (FCFP) and MACCS-167 queries stay on
the brute-force backend. There is no correctness difference, only speed.

The ``.h5`` index is built lazily and cached under
``~/.rdkitai/cache/fp/`` keyed by ``(dataset uid, spec hash, SMILES digest)``.
The digest is part of the name, so a filtered or transformed dataset never
reuses a stale index — no invalidation hook is required, and pruning happens
when a new generation is written.

Nothing here imports FPSim2 at module import time: the base build must work
without the extra installed.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
from pathlib import Path
from typing import Any

from rdkitai.engine.fp.spec import FingerprintSpec

log = logging.getLogger(__name__)

#: Families FPSim2 can index (binary, folded fingerprints).
INDEXABLE_FAMILIES = frozenset({"morgan", "rdkit", "atompair", "torsion"})

_ENGINES: dict[str, Any] = {}


def available() -> bool:
    """True when the optional ``fpsim2`` package can be imported."""
    try:
        from FPSim2 import FPSim2Engine  # noqa: F401

        return True
    except Exception:  # noqa: BLE001 — an optional dependency is never fatal
        return False


def supports(spec: FingerprintSpec) -> bool:
    """FPSim2 requirement: binary, folded, fixed-length fingerprints."""
    return (
        spec.family in INDEXABLE_FAMILIES
        and not spec.count
        and not spec.sparse
        and not spec.use_features
    )


def unsupported_reason(spec: FingerprintSpec) -> str:
    if spec.count:
        return "brute force (count fingerprints unsupported by index)"
    if spec.sparse:
        return "brute force (sparse fingerprints unsupported by index)"
    if spec.use_features:
        return "brute force (feature fingerprints unsupported by index)"
    if spec.family not in INDEXABLE_FAMILIES:
        return f"brute force ({spec.family} fingerprints unsupported by index)"
    return ""


def _fp_type(spec: FingerprintSpec) -> tuple[str, dict[str, Any]]:
    params: dict[str, Any] = {"fpSize": spec.n_bits}
    if spec.family in ("morgan", "ecfp"):
        params["radius"] = spec.radius
        if spec.use_chirality:
            params["includeChirality"] = True
        return "Morgan", params
    if spec.family == "rdkit":
        return "RDKit", params
    if spec.family == "atompair":
        return "AtomPair", params
    if spec.family == "torsion":
        return "TopologicalTorsion", params
    raise ValueError(f"unsupported fingerprint family {spec.family!r}")


def cache_root() -> Path:
    return Path.home() / ".rdkitai" / "cache" / "fp"


def index_path(dataset_uid: str, spec_hash: str, smiles_digest: str) -> Path:
    """Deterministic index path; the digest prevents stale reuse."""
    return cache_root() / f"{dataset_uid[:16]}-{spec_hash[:16]}-{smiles_digest[:16]}.h5"


def _prune_older(dataset_uid: str, keep: Path) -> None:
    prefix = f"{dataset_uid[:16]}-"
    for candidate in cache_root().glob(f"{prefix}*.h5"):
        if candidate != keep:
            with contextlib.suppress(OSError):
                candidate.unlink()


def _load(smiles_list: list, spec: FingerprintSpec, path: Path):
    from FPSim2 import FPSim2Engine
    from FPSim2.io import create_db_file

    key = str(path)
    engine = _ENGINES.get(key)
    if engine is not None:
        return engine
    fp_type, params = _fp_type(spec)
    pairs = [(smile, index) for index, smile in enumerate(smiles_list)]
    create_db_file(pairs, key, "smiles", fp_type, params)
    engine = FPSim2Engine(key)
    _ENGINES[key] = engine
    return engine


def search(
    smiles_list: list,
    spec: FingerprintSpec,
    query_smiles: str,
    *,
    dataset_uid: str,
    smiles_digest: str,
) -> dict[int, float]:
    """Return ``{row_index: similarity}`` for every indexed row.

    Rows FPSim2 cannot parse are absent from the index; callers treat a missing
    row as similarity ``0.0``, which is what the brute-force path computes for
    an empty fingerprint.
    """
    if not supports(spec):
        raise ValueError(unsupported_reason(spec) or "unsupported fingerprint spec")
    path = index_path(dataset_uid, spec.hash(), smiles_digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = _load(smiles_list, spec, path)
    _prune_older(dataset_uid, path)
    result = engine.similarity(query_smiles, 0.0)
    return {int(row): float(score) for row, score in result.tolist()}


def clear() -> None:
    """Drop cached engines (and their on-disk indexes)."""
    _ENGINES.clear()
    root = cache_root()
    if root.exists():
        for path in root.glob("*.h5"):
            with contextlib.suppress(OSError):
                path.unlink()


def smiles_digest_of(smiles: list) -> str:
    digest = hashlib.sha256()
    for value in smiles:
        digest.update(b"\x1f")
        digest.update(("" if value is None else str(value)).encode("utf-8"))
    return digest.hexdigest()
