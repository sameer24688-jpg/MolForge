"""Snapshot sizing and on-disk spill for the undo stack (P2.4).

A snapshot no longer carries molecules: with P2.1 the state is
``(df, row_ids, history, provenance)`` and Mols are re-derived on restore.
That makes snapshots cheap, but a 1M-row DataFrame copy is still hundreds of
MB, so the undo stack enforces a byte budget and spills older states to a
session-scoped cache instead of silently dropping them.

Privacy: spilled snapshots contain structures. The cache is user-scoped, is
cleared at session end unless ``keep_undo_cache`` is set, and is excluded from
the diagnostics bundle.
"""

from __future__ import annotations

import contextlib
import pickle
import time
import uuid
from pathlib import Path

#: Rough per-operation overhead (dicts/strings) when estimating a snapshot.
_BYTES_PER_OPERATION = 512


def estimate_size(state: tuple) -> int:
    """Best-effort byte estimate of a Dataset snapshot tuple.

    A store-backed snapshot is a manifest handle plus a selection, so it is
    nearly free to keep (P6.1) — no frame, no molecules.
    """
    try:
        first = state[0]
        if hasattr(first, "memory_bytes") and hasattr(first, "n_rows"):
            total = int(first.memory_bytes())
        else:
            total = int(first.memory_usage(deep=True).sum())
        row_ids = state[1] if len(state) > 1 else ()
        total += 8 * len(row_ids)
        history = state[2] if len(state) > 2 else ()
        total += _BYTES_PER_OPERATION * len(history)
        return total
    except Exception:  # noqa: BLE001 — sizing must never break undo
        return 0


def _config():
    from rdkitai.core.config import get_config

    return get_config()


def cache_root() -> Path:
    """Directory holding spilled undo snapshots."""
    return Path.home() / ".rdkitai" / "cache" / "undo"


def sweep_orphans(root: Path | str | None = None) -> int:
    """Delete abandoned per-run spill directories."""
    from rdkitai.core.run_lock import sweep_orphans as _sweep

    return _sweep(root or cache_root())


class SpillStore:
    """Pickle-based on-disk store for snapshot states, with LRU pruning."""

    def __init__(self, directory: Path | str | None = None, max_bytes: int | None = None) -> None:
        if directory is not None:
            self.directory = Path(directory)
        else:
            self.directory = cache_root() / str(uuid.uuid4())
        if max_bytes is None:
            max_bytes = int(_config().undo_cache_max_gb * 1_000_000_000)
        self.max_bytes = max(0, int(max_bytes))

    @staticmethod
    def sweep_orphans(root: Path | str | None = None) -> int:
        return sweep_orphans(root)

    def _claim(self) -> None:
        """Mark the directory as owned by this process so sweeps keep it."""
        from rdkitai.core.run_lock import RunLock

        lock = RunLock(self.directory)
        if not lock.path.exists():
            lock.acquire()

    # ------------------------------------------------------------------
    def write(self, state: tuple) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._claim()
        path = self.directory / f"snap_{int(time.time() * 1e6)}_{uuid.uuid4().hex[:8]}.pkl"
        with path.open("wb") as handle:
            pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
        self.prune()
        return path

    def read(self, path: Path | str) -> tuple:
        with Path(path).open("rb") as handle:
            return pickle.load(handle)

    # ------------------------------------------------------------------
    def total_bytes(self) -> int:
        if not self.directory.exists():
            return 0
        return sum(p.stat().st_size for p in self.directory.glob("*.pkl"))

    def prune(self) -> None:
        """Delete oldest spill files until the store is inside its budget."""
        self.directory.mkdir(parents=True, exist_ok=True)
        files = sorted(self.directory.glob("*.pkl"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        while files and total > self.max_bytes:
            oldest = files.pop(0)
            try:
                total -= oldest.stat().st_size
                oldest.unlink()
            except OSError:
                break

    def clear(self) -> None:
        """Remove every spill file (called on session close)."""
        if not self.directory.exists():
            return
        for path in self.directory.glob("*.pkl"):
            with contextlib.suppress(OSError):
                path.unlink()
