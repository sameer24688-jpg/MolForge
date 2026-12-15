"""Backend capability probe (P7.2).

Answers one question without ever raising: *which similarity backends can this
machine actually run?* The probe is cached, and every failure (missing package,
no CUDA driver, a driver/library mismatch) degrades to ``False`` with a reason
instead of an exception, so the application always starts.

``Config.device`` is ``auto`` | ``cpu`` | ``cuda``; :func:`resolve_device` turns
a request into the device that will actually be used plus an explicit fallback
reason. A requested GPU that is not usable is never a silent downgrade (P7.3).
"""

from __future__ import annotations

import importlib.util
import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache

log = logging.getLogger(__name__)

DEVICES = ("auto", "cpu", "cuda")


@dataclass(frozen=True)
class Capabilities:
    """What this machine can run, measured once and cached."""

    cpu_count: int = 1
    rdkit_version: str = ""
    fpsim2_available: bool = False
    fpsim2_version: str = ""
    cupy_available: bool = False
    cuda_available: bool = False
    cuda_version: str | None = None
    cuda_device_name: str | None = None
    cuda_device_memory_bytes: int | None = None
    cuda_error: str | None = None
    backends: dict[str, bool] = field(default_factory=dict)

    @property
    def gpu(self) -> bool:
        return self.cuda_available

    def supports(self, backend: str) -> bool:
        return bool(self.backends.get(backend, False))

    def as_dict(self) -> dict[str, object]:
        return {
            "cpu_count": self.cpu_count,
            "rdkit_version": self.rdkit_version,
            "fpsim2_available": self.fpsim2_available,
            "fpsim2_version": self.fpsim2_version,
            "cupy_available": self.cupy_available,
            "cuda_available": self.cuda_available,
            "cuda_version": self.cuda_version,
            "cuda_device_name": self.cuda_device_name,
            "cuda_device_memory_bytes": self.cuda_device_memory_bytes,
            "cuda_error": self.cuda_error,
            "backends": dict(self.backends),
        }


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - broken installs
        return False


def _fpsim2_version() -> str:
    try:
        import FPSim2  # noqa: F401

        return str(getattr(__import__("FPSim2"), "__version__", ""))
    except Exception:  # noqa: BLE001 — a broken package is "not available"
        return ""


def _cupy_probe() -> tuple[bool, bool, str | None, str | None, int | None, str | None]:
    """Return (cupy_importable, cuda_usable, version, device, memory, error)."""
    if not _module_available("cupy"):
        return False, False, None, None, None, None
    try:
        import cupy

        count = int(cupy.cuda.runtime.getDeviceCount())
        if count < 1:
            return True, False, None, None, None, "no CUDA device visible"
        version = cupy.cuda.runtime.runtimeGetVersion()
        properties = cupy.cuda.runtime.getDeviceProperties(0)
        name = properties.get("name", b"")
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        _free, total = cupy.cuda.runtime.memGetInfo()
        return True, True, str(version), str(name), int(total), None
    except Exception as exc:  # noqa: BLE001 — driver mismatch must not crash
        log.info("CUDA probe failed: %s", exc)
        return True, False, None, None, None, str(exc)


@lru_cache(maxsize=1)
def _probe_cached() -> Capabilities:
    try:
        from rdkit import rdBase

        rdkit_version = rdBase.rdkitVersion
    except Exception:  # noqa: BLE001  # pragma: no cover
        rdkit_version = ""

    fpsim2 = _module_available("FPSim2")
    cupy_ok, cuda_ok, cuda_version, device_name, memory, cuda_error = _cupy_probe()

    cuda_engine = False
    if cuda_ok:
        try:
            from FPSim2 import FPSim2CudaEngine  # noqa: F401

            cuda_engine = True
        except Exception:  # noqa: BLE001 — no CUDA build of FPSim2
            cuda_engine = False

    backends = {
        "rdkit_cpu": True,
        "fpsim2_cpu": fpsim2,
        "fpsim2_cuda": bool(cuda_ok and cuda_engine),
    }
    return Capabilities(
        cpu_count=max(1, int(os.cpu_count() or 1)),
        rdkit_version=str(rdkit_version),
        fpsim2_available=fpsim2,
        fpsim2_version=_fpsim2_version(),
        cupy_available=cupy_ok,
        cuda_available=bool(cuda_ok and cuda_engine),
        cuda_version=cuda_version,
        cuda_device_name=device_name,
        cuda_device_memory_bytes=memory,
        cuda_error=cuda_error,
        backends=backends,
    )


def probe(refresh: bool = False) -> Capabilities:
    """Return cached capabilities; *refresh* re-probes the machine."""
    if refresh:
        _probe_cached.cache_clear()
    return _probe_cached()


def resolve_device(
    requested: str, capabilities: Capabilities | None = None
) -> tuple[str, str | None]:
    """Return ``(device, fallback_reason)`` for a ``auto|cpu|cuda`` request."""
    caps = capabilities or probe()
    requested = (requested or "auto").lower()
    if requested not in DEVICES:
        return "cpu", f"unknown device {requested!r}; using cpu"
    if requested == "cpu":
        return "cpu", None
    if requested == "cuda":
        if caps.cuda_available:
            return "cuda", None
        if not caps.cupy_available:
            return "cpu", "GPU requested, fell back to CPU: cupy is not installed"
        if caps.cuda_error:
            return (
                "cpu",
                f"GPU requested, fell back to CPU: {caps.cuda_error}",
            )
        return (
            "cpu",
            "GPU requested, fell back to CPU: no CUDA-capable device with an FPSim2 "
            "CUDA build",
        )
    return ("cuda" if caps.cuda_available else "cpu"), None
