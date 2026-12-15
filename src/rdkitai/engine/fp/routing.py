"""Similarity backend routing and device provenance (P7.1–P7.4).

One decision point turns *(row count, fingerprint spec, requested device,
machine capabilities)* into a backend choice with a recorded reason. The reason
is stored in the operation history so a reviewer can see why an index was or was
not used, and so a GPU request that fell back to CPU is visible rather than
silent.

Routing rules (plan P7.1):

- FPSim2 indexes **binary, folded** fingerprints of a fixed length only.
  ``count``, ``sparse``, feature (FCFP) and MACCS-167 fingerprints use the
  brute-force backend with a logged notice. There is no correctness
  difference, only speed.
- The index is used above ``config.index_row_threshold``; below it, building an
  index costs more than the scan it replaces.
- A CUDA request is honoured only when the machine can run it; otherwise the
  choice carries an explicit fallback reason.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from rdkitai.engine.fp import capabilities as caps_mod
from rdkitai.engine.fp.backends import fpsim2_cpu, fpsim2_cuda
from rdkitai.engine.fp.spec import FingerprintSpec

log = logging.getLogger(__name__)

BRUTE_FORCE = "rdkit_cpu"
FPSIM2_CPU = "fpsim2_cpu"
FPSIM2_CUDA = "fpsim2_cuda"


@dataclass(frozen=True)
class BackendChoice:
    """Which backend a similarity query will use, and why."""

    backend: str = BRUTE_FORCE
    device: str = "cpu"
    indexed: bool = False
    reason: str = ""
    fallback_reason: str | None = None

    def provenance(self) -> dict[str, object]:
        """History-ready device/backend record (P7.4)."""
        record: dict[str, object] = {
            "backend": self.backend,
            "device": self.device,
            "indexed": self.indexed,
        }
        if self.reason:
            record["backend_reason"] = self.reason
        if self.fallback_reason:
            record["fallback_reason"] = self.fallback_reason
        return record


def choose_backend(
    n_rows: int,
    spec: FingerprintSpec,
    *,
    requested_device: str | None = None,
    capabilities: caps_mod.Capabilities | None = None,
    index_row_threshold: int | None = None,
) -> BackendChoice:
    """Return the backend choice for one similarity query."""
    from rdkitai.core.config import get_config

    config = get_config()
    caps = capabilities or caps_mod.probe()
    threshold = (
        int(index_row_threshold)
        if index_row_threshold is not None
        else int(config.index_row_threshold)
    )
    device, fallback = caps_mod.resolve_device(
        requested_device or config.device, caps
    )

    if not fpsim2_cpu.supports(spec):
        return BackendChoice(
            backend=BRUTE_FORCE,
            device="cpu",
            reason=fpsim2_cpu.unsupported_reason(spec) or "unsupported fingerprint",
            fallback_reason=fallback,
        )
    if n_rows < threshold:
        return BackendChoice(
            backend=BRUTE_FORCE,
            device="cpu",
            reason=f"brute force ({n_rows:,} rows below index_row_threshold={threshold:,})",
            fallback_reason=fallback,
        )

    if device == "cuda" and caps.supports(FPSIM2_CUDA):
        return BackendChoice(
            backend=FPSIM2_CUDA,
            device="cuda",
            indexed=True,
            reason="FPSim2 CUDA index",
            fallback_reason=fallback,
        )
    if caps.supports(FPSIM2_CPU):
        return BackendChoice(
            backend=FPSIM2_CPU,
            device="cpu",
            indexed=True,
            reason="FPSim2 CPU index",
            fallback_reason=fallback,
        )
    missing = (
        "fpsim2 is not installed"
        if not caps.fpsim2_available
        else "fpsim2 could not be used"
    )
    return BackendChoice(
        backend=BRUTE_FORCE,
        device="cpu",
        reason=f"brute force ({missing})",
        fallback_reason=fallback,
    )


def similarity_vector(
    smiles_list: list,
    spec: FingerprintSpec,
    query_smiles: str,
    query_bits: list[int],
    *,
    dataset_uid: str,
    smiles_digest: str,
    brute_force,
    requested_device: str | None = None,
) -> tuple[list[float], BackendChoice]:
    """Compute all similarities, falling back to brute force on any failure.

    *brute_force* is a zero-argument callable returning the full similarity
    vector (used when no index is chosen, and as the safety net).
    """
    choice = choose_backend(len(smiles_list), spec, requested_device=requested_device)
    if not choice.indexed:
        return brute_force(), choice

    try:
        if choice.backend == FPSIM2_CUDA:
            hits = fpsim2_cuda.search(
                smiles_list, spec, query_smiles,
                dataset_uid=dataset_uid, smiles_digest=smiles_digest,
            )
        else:
            hits = fpsim2_cpu.search(
                smiles_list, spec, query_smiles,
                dataset_uid=dataset_uid, smiles_digest=smiles_digest,
            )
    except Exception as exc:  # noqa: BLE001 — an index failure must be visible
        log.warning("%s failed, using brute force: %s", choice.backend, exc)
        return brute_force(), replace(
            choice,
            backend=BRUTE_FORCE,
            device="cpu",
            indexed=False,
            reason=f"brute force ({choice.backend} failed: {type(exc).__name__})",
            fallback_reason=choice.fallback_reason
            or f"{choice.backend} failed: {exc}",
        )

    values = [float(hits.get(index, 0.0)) for index in range(len(smiles_list))]
    return values, choice
