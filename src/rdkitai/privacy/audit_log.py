"""Append-only JSONL audit log.

Every egress event (allowed or blocked) is recorded here so that a human
can later verify that zero structural information left the machine.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

_LOG_DIR = Path.home() / ".rdkitai" / "audit"
_LOG_PATH = _LOG_DIR / "egress_audit.jsonl"

_lock = threading.Lock()

_KEY_FIELD_HINTS = ("key", "token", "secret", "password", "auth")


def _redact(value: Any) -> Any:
    """Recursively replace key-like values with ``***``."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if any(hint in str(k).lower() for hint in _KEY_FIELD_HINTS):
                out[k] = "***"
            else:
                out[k] = _redact(v)
        return out
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def _ensure_dir() -> None:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)


def log_event(
    event: str,
    tier: str,
    allowed: bool,
    details: dict[str, Any] | None = None,
    log_path: Path | None = None,
) -> None:
    """Append one event to the audit log.

    Args:
        event: Short label, e.g. ``"egress_check"``, ``"egress_blocked"``.
        tier: Privacy tier at the time of the event.
        allowed: Whether the payload was permitted to leave.
        details: Optional extra context (must be JSON-serializable).
        log_path: Override the default log path (for testing).
    """
    record = {
        "timestamp": time.time(),
        "iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "event": event,
        "tier": tier,
        "allowed": allowed,
        "details": _redact(details or {}),
    }
    target = log_path or _LOG_PATH

    with _lock:
        _ensure_dir()
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def get_audit_trail(log_path: Path | None = None, limit: int = 1000) -> list[dict[str, Any]]:
    """Read the most recent *limit* events from the audit log."""
    target = log_path or _LOG_PATH
    if not target.exists():
        return []
    events: list[dict[str, Any]] = []
    with open(target, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events[-limit:]


def count_blocked(log_path: Path | None = None) -> int:
    """Return the number of blocked egress events in the log."""
    return sum(1 for e in get_audit_trail(log_path) if not e.get("allowed", True))
