"""Opt-in local usage telemetry (plan P3.5).

Appends one JSON line per executed operation to ``~/.rdkitai/usage.jsonl``::

    {"ts": ..., "op": "compute_mw", "dataset_rows": 1000,
     "params_changed": ["n_bits"], "duration_ms": 12.5, "cancelled": false}

Only *names* are recorded — never SMILES, structures, fingerprints or parameter
values — and nothing leaves the machine. Recording is disabled unless
``Config.usage_telemetry`` is set (decision 7: opt-in, local JSONL only).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: Keys allowed in one usage event. Anything else is dropped.
ALLOWED_KEYS: tuple[str, ...] = (
    "ts",
    "op",
    "dataset_rows",
    "params_changed",
    "duration_ms",
    "cancelled",
)


def usage_path() -> Path:
    """Return the local JSONL telemetry path."""
    return Path.home() / ".rdkitai" / "usage.jsonl"


def is_enabled() -> bool:
    """Return True when the user opted in to local telemetry."""
    from rdkitai.core.config import get_config

    return bool(getattr(get_config(), "usage_telemetry", False))


def record_op(
    op: str,
    *,
    dataset_rows: int,
    params_changed: Iterable[str] = (),
    duration_ms: float,
    cancelled: bool = False,
    path: str | Path | None = None,
) -> bool:
    """Append one event; return True when a line was written.

    Never raises: telemetry must not break an operation.
    """
    if not is_enabled():
        return False
    event = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "op": str(op),
        "dataset_rows": int(dataset_rows),
        "params_changed": sorted(str(name) for name in params_changed),
        "duration_ms": round(float(duration_ms), 3),
        "cancelled": bool(cancelled),
    }
    try:
        target = Path(path) if path is not None else usage_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
    except OSError:
        return False
    return True


def read_events(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Read the local usage log, dropping malformed lines."""
    target = Path(path) if path is not None else usage_path()
    if not target.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(raw, dict):
            continue
        events.append({key: raw[key] for key in ALLOWED_KEYS if key in raw})
    return events


def report(events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Aggregate events into op frequency, default-change rate and slowest ops."""
    rows = read_events() if events is None else events
    counts: Counter[str] = Counter()
    changed: Counter[str] = Counter()
    durations: dict[str, list[float]] = {}
    for event in rows:
        op = event.get("op")
        if not isinstance(op, str):
            continue
        counts[op] += 1
        if event.get("params_changed"):
            changed[op] += 1
        try:
            durations.setdefault(op, []).append(float(event.get("duration_ms", 0.0)))
        except (TypeError, ValueError):
            continue

    ops = [
        {
            "op": op,
            "count": count,
            "default_change_rate": round(changed[op] / count, 3),
            "mean_ms": round(sum(durations.get(op, [0.0])) / max(len(durations.get(op, [])), 1), 2),
            "max_ms": round(max(durations.get(op, [0.0])), 2),
        }
        for op, count in counts.most_common()
    ]
    slowest = sorted(ops, key=lambda row: row["mean_ms"], reverse=True)[:5]
    return {"total_ops": len(rows), "ops": ops, "slowest": slowest}


def format_report(events: list[dict[str, Any]] | None = None) -> str:
    """Render the usage report as plain text for the CLI."""
    data = report(events)
    if not data["total_ops"]:
        return (
            "No usage events recorded. Enable local telemetry with "
            "config.usage_telemetry = true (opt-in; never leaves this machine)."
        )
    lines = [f"Recorded operations: {data['total_ops']}", "", "Op frequency:"]
    for row in data["ops"]:
        lines.append(
            f"  {row['op']:<32} {row['count']:>6} runs  "
            f"default-change {row['default_change_rate']:.0%}  "
            f"mean {row['mean_ms']:>8.2f} ms"
        )
    lines += ["", "Slowest ops (mean):"]
    for row in data["slowest"]:
        lines.append(f"  {row['op']:<32} {row['mean_ms']:>10.2f} ms")
    return "\n".join(lines)
