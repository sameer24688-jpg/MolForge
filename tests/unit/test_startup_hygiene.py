"""GR.5 — run locks and orphan sweep."""

from __future__ import annotations

import json
import time
from pathlib import Path

from rdkitai.core.run_lock import RunLock, sweep_orphans


def test_stale_lock_is_swept(tmp_path: Path):
    orphan = tmp_path / "old"
    orphan.mkdir()
    (orphan / "lock.json").write_text(
        json.dumps({"pid": 999_999_999, "started": time.time() - 10 * 86400}),
        encoding="utf-8",
    )
    live = tmp_path / "live"
    lock = RunLock(live)
    assert lock.acquire()
    removed = sweep_orphans(tmp_path)
    assert removed >= 1
    assert not orphan.exists()
    assert live.exists()
    lock.release()


def test_run_lock_roundtrip(tmp_path: Path):
    lock = RunLock(tmp_path / "run")
    assert lock.acquire()
    assert not lock.is_stale()
    lock.release()
    assert lock.is_stale()


def test_live_but_expired_lock_is_stale(tmp_path: Path):
    """A recycled pid must not keep an ancient lock alive forever."""
    import os

    run = tmp_path / "run"
    run.mkdir()
    (run / "lock.json").write_text(
        json.dumps({"pid": os.getpid(), "started": time.time() - 8 * 86400}),
        encoding="utf-8",
    )
    assert RunLock(run, max_age_days=7).is_stale()
