"""CPU fingerprint backend built on RDKit's fingerprint generators.

Verified API surface for RDKit 2026.09.1:

- Morgan/ECFP: ``GetMorganGenerator(radius, fpSize, includeChirality)``;
  feature (FCFP) via ``GetMorganFeatureAtomInvGen`` atom invariants.
- RDKitFP: ``GetRDKitFPGenerator(fpSize)``.
- Atom pair / topological torsion: ``GetAtomPairGenerator`` /
  ``GetTopologicalTorsionGenerator``.
- MACCS: ``MACCSkeys.GenMACCSKeys`` (167 bits).

``fingerprint(mol, spec)`` returns ``(indices, values)`` where ``values`` is
``None`` for binary fingerprints. ``compute_dataset`` increments the global
``FINGERPRINTS_COMPUTED`` counter so tests can assert cache hits compute zero
new fingerprints.
"""

from __future__ import annotations

import threading
from typing import Any

from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from rdkitai.engine.fp.spec import FingerprintSpec

#: Instrumented counter — incremented once per dataset molecule fingerprint.
FINGERPRINTS_COMPUTED = 0
_COUNTER_LOCK = threading.Lock()


def _morgan_generator(spec: FingerprintSpec):
    kwargs = {
        "radius": spec.radius,
        "fpSize": spec.n_bits,
        "includeChirality": spec.use_chirality,
    }
    if spec.count:
        kwargs["countSimulation"] = True
    if spec.use_features:
        kwargs["atomInvariantsGenerator"] = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
    return rdFingerprintGenerator.GetMorganGenerator(**kwargs)


def _on_bits(spec: FingerprintSpec, mol) -> tuple[list[int], list[int] | None]:
    """Return (indices, values) for one molecule."""
    if spec.family in ("morgan", "ecfp"):
        gen = _morgan_generator(spec)
        if spec.count:
            fp = gen.GetCountFingerprint(mol)
            elems = fp.GetNonzeroElements()
            return list(elems.keys()), list(elems.values())
        if spec.sparse:
            fp = gen.GetSparseFingerprint(mol)
            elems = fp.GetNonzeroElements()
            return list(elems.keys()), None
        fp = gen.GetFingerprint(mol)
        return list(fp.GetOnBits()), None

    if spec.family == "rdkit":
        gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=spec.n_bits)
        return list(gen.GetFingerprint(mol).GetOnBits()), None

    if spec.family == "atompair":
        gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=spec.n_bits)
        return list(gen.GetFingerprint(mol).GetOnBits()), None

    if spec.family == "torsion":
        gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=spec.n_bits)
        return list(gen.GetFingerprint(mol).GetOnBits()), None

    if spec.family == "maccs":
        fp = MACCSkeys.GenMACCSKeys(mol)
        return list(fp.GetOnBits()), None

    raise ValueError(f"unsupported fingerprint family {spec.family!r}")


def fingerprint(mol: Any, spec: FingerprintSpec) -> tuple[list[int], list[int] | None]:
    """Compute one fingerprint. Returns ([], None) for a ``None`` molecule."""
    if mol is None:
        return [], None
    return _on_bits(spec, mol)


def compute_dataset(mols: list, spec: FingerprintSpec) -> list[tuple[list[int], list[int] | None]]:
    """Compute fingerprints for every molecule, incrementing the counter."""
    global FINGERPRINTS_COMPUTED
    rows: list[tuple[list[int], list[int] | None]] = []
    computed = 0
    for mol in mols:
        if mol is not None:
            computed += 1
        rows.append(fingerprint(mol, spec))
    if computed:
        with _COUNTER_LOCK:
            FINGERPRINTS_COMPUTED += computed
    return rows


def _fp_chunk(smiles_chunk: list, spec: FingerprintSpec) -> list[tuple[list, int]]:
    """Worker: fingerprint one SMILES chunk, returning (rows, computed_count).

    Returned as a one-element list so ``map_chunks`` flattens it to a single
    pair per chunk rather than two scalars.
    """
    from rdkitai.engine.molecules import mol_from_smiles

    rows: list[tuple[list[int], list[int] | None]] = []
    computed = 0
    for smiles in smiles_chunk:
        mol = mol_from_smiles(smiles)
        if mol is not None:
            computed += 1
        rows.append(fingerprint(mol, spec))
    return [(rows, computed)]


def compute_smiles(smiles: list, spec: FingerprintSpec) -> list[tuple[list[int], list[int] | None]]:
    """Chunked fingerprint generation from SMILES (P2.3).

    SMILES cross the process boundary; the parent aggregates the per-chunk
    counters so cache-hit assertions remain meaningful under ``n_jobs > 1``.
    """
    from functools import partial

    from rdkitai.core.config import get_config
    from rdkitai.engine.executor import map_chunks

    global FINGERPRINTS_COMPUTED
    cfg = get_config()
    if not smiles:
        return []
    results = map_chunks(
        smiles,
        partial(_fp_chunk, spec=spec),
        chunk_size=cfg.chunk_size,
        n_jobs=cfg.n_jobs,
    )
    rows: list[tuple[list[int], list[int] | None]] = []
    total = 0
    for chunk_rows, computed in results:
        rows.extend(chunk_rows)
        total += computed
    if total:
        with _COUNTER_LOCK:
            FINGERPRINTS_COMPUTED += total
    return rows
