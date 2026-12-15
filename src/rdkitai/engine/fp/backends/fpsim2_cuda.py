"""FPSim2 CUDA similarity backend (P7.3, optional extra).

``[gpu]`` installs ``cupy-cuda12x``; the base build never depends on it. The
CUDA engine consumes the same ``.h5`` index as the CPU backend, so results are
identical (GATE 4 proves hit-set equality on the target hardware).

A requested GPU that cannot run is **never** a silent downgrade: the routing
layer returns a fallback reason and the GUI status bar shows it.
"""

from __future__ import annotations

import logging
from typing import Any

from rdkitai.engine.fp.backends import fpsim2_cpu
from rdkitai.engine.fp.spec import FingerprintSpec

log = logging.getLogger(__name__)

_ENGINES: dict[str, Any] = {}


class CudaUnavailableError(RuntimeError):
    """Raised when a CUDA search is requested on a machine that cannot run one."""


def available() -> bool:
    """True when cupy and the FPSim2 CUDA engine are both importable."""
    from rdkitai.engine.fp.capabilities import probe

    return probe().supports("fpsim2_cuda")


def supports(spec: FingerprintSpec) -> bool:
    return fpsim2_cpu.supports(spec)


def _engine(smiles_list: list, spec: FingerprintSpec, dataset_uid: str, digest: str):
    from FPSim2 import FPSim2CudaEngine

    cpu_path = fpsim2_cpu.index_path(dataset_uid, spec.hash(), digest)
    cpu_path.parent.mkdir(parents=True, exist_ok=True)
    # Build the on-disk index on the CPU path first (identical bits), then load
    # it on the device.
    fpsim2_cpu._load(smiles_list, spec, cpu_path)  # noqa: SLF001 — shared builder
    key = str(cpu_path)
    engine = _ENGINES.get(key)
    if engine is None:
        engine = FPSim2CudaEngine(key)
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
    """Return ``{row_index: similarity}`` using the CUDA engine."""
    if not available():
        raise CudaUnavailableError(
            "cupy/FPSim2 CUDA engine is not available on this machine"
        )
    if not supports(spec):
        raise ValueError(fpsim2_cpu.unsupported_reason(spec) or "unsupported spec")
    engine = _engine(smiles_list, spec, dataset_uid, smiles_digest)
    result = engine.similarity(query_smiles, 0.0)
    return {int(row): float(score) for row, score in result.tolist()}


def clear() -> None:
    _ENGINES.clear()
