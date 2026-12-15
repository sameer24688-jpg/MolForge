"""P0.4 — process pools work under Windows ``spawn`` and the frozen entry.

Workers passed to a pool must be module-level functions so they can be
re-imported by the child process. The frozen-exe portion needs a PyInstaller
build and runs only in the nightly suite (``slow`` marker).
"""

from __future__ import annotations

import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _spawn_worker(x: int) -> int:
    """Module-level worker — required for Windows spawn pools."""
    return x * x


def test_spawn_process_pool_smoke():
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        assert list(ex.map(_spawn_worker, range(8))) == [i * i for i in range(8)]


def test_frozen_entry_pool_smoke():
    exe = REPO_ROOT / "dist" / "MolForge" / "MolForge.exe"
    if not exe.exists():
        pytest.skip("frozen build not present")
    result = subprocess.run(
        [str(exe), "pool-smoke"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "pool-smoke OK" in result.stdout
