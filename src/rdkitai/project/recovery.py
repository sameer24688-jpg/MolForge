"""Crash recovery metadata; deliberately excludes structures and SMILES."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _payload(session: Any, ui_state: dict[str, Any] | None = None) -> dict[str, Any]:
    data = session.to_dict() if hasattr(session, "to_dict") else dict(session or {})
    return {
        "input_path": str(data.get("input_path", "")),
        "op_names": [
            str(step.get("op", ""))
            for step in data.get("resolved_ops", [])
            if isinstance(step, dict)
        ],
        "row_count": data.get("row_count"),
        "ui_state": dict(ui_state or {}),
    }


def write_recovery(path: str | Path, session: Any, ui_state: dict[str, Any] | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(_payload(session, ui_state), handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return target


def read_recovery(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("recovery file must contain an object")
    return data


def list_stale(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.exists():
        return []
    return sorted(root.glob("*.json"), key=lambda path: path.stat().st_mtime)
