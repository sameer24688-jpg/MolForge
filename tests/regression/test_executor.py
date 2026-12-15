"""P2.2 — chunked executor: order, progress, cancellation, spawn safety."""

from __future__ import annotations

import time

import pytest

from rdkitai.engine.executor import CancelledError, map_chunks


def _double(chunk: list) -> list:
    """Module-level worker (picklable across the process boundary)."""
    return [x * 2 for x in chunk]


def _tiny(chunk: list) -> list:
    return chunk


def test_order_preserved_sequential():
    assert map_chunks(range(10), _double, chunk_size=3, n_jobs=1) == [x * 2 for x in range(10)]


def test_order_preserved_parallel():
    out = map_chunks(range(2000), _double, chunk_size=64, n_jobs=2)
    assert out == [x * 2 for x in range(2000)]


def test_progress_is_monotonic_and_completes():
    seen: list[int] = []
    map_chunks(range(100), _double, chunk_size=10, n_jobs=1, progress=seen.append)
    assert seen == sorted(seen)
    assert seen[-1] == 100


def test_empty_input():
    assert map_chunks([], _double) == []


def test_cancel_is_prompt():
    calls = {"n": 0}

    def cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    started = time.time()
    with pytest.raises(CancelledError):
        map_chunks(range(100_000), _tiny, chunk_size=500, n_jobs=2, cancel=cancel)
    assert time.time() - started < 5.0


def test_worker_exception_propagates():
    def boom(chunk: list) -> list:
        raise RuntimeError("worker failed")

    with pytest.raises(RuntimeError, match="worker failed"):
        map_chunks(range(10), boom, chunk_size=2, n_jobs=1)
