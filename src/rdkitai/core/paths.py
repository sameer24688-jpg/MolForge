"""Central path resolution for MolForge.

All filesystem paths that point outside the package are registered here,
so they are easy to audit and update in one place.

Convertia is an **optional** bridge (binary ``.cdx`` via OpenBabel). Its
resolution is lazy: importing this module never raises when Convertia is
absent. ``CONVERTIA_AVAILABLE`` reports whether a checkout was found.

Convertia resolution order (first hit wins):

1. ``CONVERTIA_PATH`` environment variable
2. Frozen PyInstaller bundle (``sys._MEIPASS``)
3. ``convertia/`` next to the executable (portable layout)
4. Sibling ``../Convertia`` of the repository root (dev checkout)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Sentinel distinguishing "not yet resolved" from "resolved to None".
_UNSET = object()
_CONVERTIA_PATH: Path | None | object = _UNSET


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _meipass() -> Path | None:
    if not _is_frozen():
        return None
    raw = getattr(sys, "_MEIPASS", None)
    return Path(raw) if raw else None


def _project_root() -> Path:
    # paths.py lives at <repo>/src/rdkitai/core/paths.py
    return Path(__file__).resolve().parent.parent.parent.parent


def _candidate_convertia_roots() -> list[Path]:
    candidates: list[Path] = []

    env = os.environ.get("CONVERTIA_PATH", "").strip()
    if env:
        candidates.append(Path(env))

    meipass = _meipass()
    if meipass is not None:
        candidates.append(meipass)
        candidates.append(meipass / "convertia")

    if _is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir)
        candidates.append(exe_dir / "convertia")
        candidates.append(exe_dir / "_internal")
        candidates.append(exe_dir / "_internal" / "convertia")

    # Dev: sibling of the repository root, e.g. <workspace>/Convertia
    candidates.append(_project_root().parent / "Convertia")

    return candidates


def _looks_like_convertia(root: Path) -> bool:
    return (root / "sdf_csv_converter").is_dir()


def resolve_convertia_path() -> Path:
    """Locate the Convertia root that contains ``sdf_csv_converter``.

    Raises:
        RuntimeError: if no Convertia checkout can be found.
    """
    tried: list[str] = []
    for candidate in _candidate_convertia_roots():
        tried.append(str(candidate))
        try:
            if candidate.is_dir() and _looks_like_convertia(candidate):
                return candidate.resolve()
        except OSError:
            continue
    raise RuntimeError(
        "Convertia not found. Looked in:\n  - "
        + "\n  - ".join(tried)
        + "\nSet CONVERTIA_PATH or place sdf_csv_converter next to the app."
    )


def detect_convertia() -> Path | None:
    """Return the resolved Convertia root, or ``None`` when unavailable.

    Never raises; the result is cached after the first call.
    """
    global _CONVERTIA_PATH
    if _CONVERTIA_PATH is _UNSET:
        try:
            _CONVERTIA_PATH = resolve_convertia_path()
        except (RuntimeError, OSError):
            _CONVERTIA_PATH = None
    return _CONVERTIA_PATH  # type: ignore[return-value]


def require_convertia() -> Path:
    """Return the Convertia root and ensure it is importable.

    Raises:
        RuntimeError: naming the fix when Convertia is unavailable.
    """
    root = detect_convertia()
    if root is None:
        raise RuntimeError(
            "Convertia is required for binary .cdx support but was not found. "
            "Set CONVERTIA_PATH to a checkout containing sdf_csv_converter, or "
            "convert the .cdx file to CDXML/SDF externally."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def get_convertia_path() -> Path | None:
    """Return the resolved Convertia root directory, or ``None`` if absent."""
    return detect_convertia()


CONVERTIA_AVAILABLE = detect_convertia() is not None


# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
if _is_frozen():
    PROJECT_ROOT = Path(sys.executable).resolve().parent
    SRC_ROOT = _meipass() or PROJECT_ROOT
else:
    PROJECT_ROOT = _project_root()
    SRC_ROOT = PROJECT_ROOT / "src"
