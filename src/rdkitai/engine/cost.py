"""Rough operation time estimates from the committed performance baseline (G5.1).

``estimate_seconds`` is a *planning* hint for the Tools panel: it reads the
largest row count in ``tests/performance/baseline.json`` and scales the
recorded timings linearly (quadratically for pairwise ops) by row count and
core count. It never promises precision, and ``None`` means "no estimate" —
callers must not block on it.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

#: Per-row cost multiplier for the ETKDG embed pass in docking readiness.
_ETKDG_FACTOR = 200.0

_BASELINE_PATH = Path(__file__).resolve().parents[3] / "tests" / "performance" / "baseline.json"

#: Ops whose cost grows quadratically with the row count.
_QUADRATIC_OPS = frozenset({"cluster_butina", "cluster_leader", "similarity_matrix"})

#: Ops that scan the fingerprint store once per query.
_FP_SCAN_OPS = frozenset({"similarity_search", "filter_similarity"})


@functools.lru_cache(maxsize=1)
def _rates() -> dict[str, Any]:
    """Per-row timings derived from the largest recorded benchmark size."""
    if not _BASELINE_PATH.exists():
        return {}
    try:
        data = json.loads(_BASELINE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    rows = data.get("rows") or {}
    if not rows:
        return {}
    largest = max((int(key) for key in rows), default=0)
    entry = rows.get(str(largest)) or {}
    n_desc = int(data.get("descriptor_count") or 1)

    def rate(key: str, divisor: float) -> float | None:
        value = entry.get(key)
        if not value:
            return None
        return float(value) / max(1.0, float(divisor))

    return {
        "rows": largest,
        "descriptor_per_op_per_row": rate("descriptors_39_s_n_jobs_1", largest * n_desc),
        "ecfp4_per_row": rate("ecfp4_s", largest),
        "tanimoto_per_row": rate("tanimoto_0.7_s", largest),
    }


def _linear(per_row: float | None, n_rows: int, n_jobs: int) -> float | None:
    if per_row is None:
        return None
    return float(n_rows) * float(per_row) / max(1, int(n_jobs))


def estimate_seconds(
    op: Any,
    n_rows: int,
    n_jobs: int = 1,
    params: dict[str, Any] | None = None,
) -> float | None:
    """Return a rough seconds estimate for *op* on *n_rows*, or ``None``.

    *op* may be an op name or a registered :class:`Op`. *params* is optional
    and used only for flags such as docking ``embed``.
    """
    if int(n_rows) <= 0:
        return 0.0
    rates = _rates()
    if not rates:
        return None

    from rdkitai.engine.registry import REGISTRY

    name = op if isinstance(op, str) else getattr(op, "name", None)
    if not name:
        return None
    if name not in REGISTRY:
        return None
    op_obj = REGISTRY.get(name)

    if name in _FP_SCAN_OPS:
        ecfp4 = _linear(rates.get("ecfp4_per_row"), n_rows, n_jobs)
        tanimoto = _linear(rates.get("tanimoto_per_row"), n_rows, n_jobs)
        if ecfp4 is None or tanimoto is None:
            return None
        return ecfp4 + tanimoto

    if name in _QUADRATIC_OPS:
        ecfp4 = _linear(rates.get("ecfp4_per_row"), n_rows, n_jobs)
        tanimoto = rates.get("tanimoto_per_row")
        if ecfp4 is None or tanimoto is None:
            return ecfp4
        pairs = n_rows * (n_rows - 1) / 2.0
        return ecfp4 + pairs * tanimoto / max(1, int(n_jobs))

    if name == "compute_fingerprint":
        return _linear(rates.get("ecfp4_per_row"), n_rows, n_jobs)

    if op_obj.category == "descriptors":
        per_row = rates.get("descriptor_per_op_per_row")
        return _linear(per_row, n_rows, n_jobs)

    if name == "assess_docking_readiness":
        per_row = rates.get("descriptor_per_op_per_row")
        if per_row is None:
            return None
        factor = _ETKDG_FACTOR if (params or {}).get("embed") else 1.0
        return float(n_rows) * per_row * factor / max(1, int(n_jobs))

    return None
