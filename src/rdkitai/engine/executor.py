"""Chunked, ordered execution with progress and cancellation (P2.2).

Every bulk chemistry operation goes through :func:`map_chunks` so that:

- results are returned **in input order**, regardless of worker count;
- ``n_jobs=1`` and ``n_jobs=N`` are observationally identical;
- progress is monotonic and cancellation is checked between chunks;
- RDKit Mol objects never cross a process boundary (callers pass SMILES).

Pickling note: with ``n_jobs > 1`` the worker callable must be importable
(a module-level function or ``functools.partial`` of one). If it is not, the
executor transparently falls back to threads and logs a warning — that keeps
GUI code working while the deterministic tests use module-level functions.
"""

from __future__ import annotations

import logging
import os
import pickle
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from typing import Any

from rdkitai.engine.molecules import DEFAULT_CHUNK_SIZE, iter_chunks

log = logging.getLogger(__name__)


class CpuBudget:
    """Simple shared CPU budget for compute and auxiliary workers."""

    def __init__(self, total: int | None = None) -> None:
        self.total = max(1, int(total or max(1, (os.cpu_count() or 1) - 1)))
        self._used = 0
        self._lock = threading.Lock()

    @property
    def available(self) -> int:
        with self._lock:
            return max(0, self.total - self._used)

    def claim(self, amount: int = 1) -> bool:
        amount = max(1, int(amount))
        with self._lock:
            if self._used + amount > self.total:
                return False
            self._used += amount
            return True

    def release(self, amount: int = 1) -> None:
        with self._lock:
            self._used = max(0, self._used - max(1, int(amount)))


_POOL: ProcessPoolExecutor | None = None
_POOL_SIZE = 0
_POOL_LOCK = threading.Lock()


def get_pool(n_jobs: int | None = None) -> ProcessPoolExecutor | None:
    """Return a persistent process pool, or ``None`` for single-thread mode."""
    global _POOL, _POOL_SIZE
    size = int(n_jobs or 1)
    if size <= 1:
        return None
    with _POOL_LOCK:
        if _POOL is None or size != _POOL_SIZE:
            if _POOL is not None:
                # wait=False: joining workers while holding _POOL_LOCK would
                # deadlock any other thread that calls get_pool() meanwhile.
                _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = ProcessPoolExecutor(max_workers=size)
            _POOL_SIZE = size
        return _POOL


def _discard_pool(pool: Any) -> None:
    """Forget *pool* if it is still the persistent one (a worker died in it)."""
    global _POOL, _POOL_SIZE
    with _POOL_LOCK:
        if _POOL is pool:
            _POOL = None
            _POOL_SIZE = 0
    pool.shutdown(wait=False, cancel_futures=True)


def shutdown_pool(wait: bool = True) -> None:
    global _POOL, _POOL_SIZE
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.shutdown(wait=wait, cancel_futures=True)
            _POOL = None
            _POOL_SIZE = 0

#: Per-thread hooks so a worker can wire GUI signals without threading a
#: callback through every op signature.
_LOCAL = threading.local()


def set_progress_callback(callback: Callable[[int], None] | None) -> None:
    _LOCAL.progress = callback


def set_cancel_predicate(predicate: Callable[[], bool] | None) -> None:
    _LOCAL.cancel = predicate


def _thread_progress() -> Callable[[int], None] | None:
    return getattr(_LOCAL, "progress", None)


def _thread_cancel() -> Callable[[], bool] | None:
    return getattr(_LOCAL, "cancel", None)


class CancelledError(RuntimeError):
    """Raised when a caller cancels a running :func:`map_chunks`."""


def _picklable(fn: Callable[..., Any]) -> bool:
    try:
        pickle.dumps(fn)
    except Exception:  # noqa: BLE001 — any pickling failure means "not picklable"
        return False
    return True


def map_chunks(
    items: Iterable[Any],
    fn: Callable[[list], list],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    n_jobs: int = 1,
    progress: Callable[[int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> list:
    """Apply *fn* to each chunk of *items* and concatenate the results in order.

    Args:
        items: values (normally SMILES strings) to process.
        fn: callable taking one chunk (a list) and returning a list of results.
        chunk_size: number of items per chunk (>= 1).
        n_jobs: 1 = in-process; >1 = process pool (thread fallback if the
            callable cannot be pickled).
        progress: optional callback receiving 0..100.
        cancel: optional predicate; when true, execution stops promptly.
    """
    chunks = list(iter_chunks(items, chunk_size))
    total = len(chunks)
    if progress is None:
        progress = _thread_progress()
    if cancel is None:
        cancel = _thread_cancel()
    if total == 0:
        if progress is not None:
            progress(100)
        return []

    if n_jobs <= 1:
        results: list = []
        for i, chunk in enumerate(chunks):
            if cancel is not None and cancel():
                raise CancelledError("cancelled")
            results.extend(fn(chunk))
            if progress is not None:
                progress(int((i + 1) * 100 / total))
        return results

    pool_cls: type = ProcessPoolExecutor
    if not _picklable(fn):
        log.warning("map_chunks: worker is not picklable; falling back to threads")
        pool_cls = ThreadPoolExecutor  # type: ignore[assignment]

    ordered: list[list | None] = [None] * total
    window = max(1, n_jobs * 2)
    pending: dict[Any, int] = {}

    if pool_cls is ProcessPoolExecutor:
        pool = get_pool(n_jobs)
    else:
        pool = ThreadPoolExecutor(max_workers=n_jobs)
    owns_pool = pool_cls is not ProcessPoolExecutor
    try:
        next_index = 0
        completed = 0
        while next_index < total or pending:
            if cancel is not None and cancel():
                for future in pending:
                    future.cancel()
                raise CancelledError("cancelled")
            while next_index < total and len(pending) < window:
                future = pool.submit(fn, chunks[next_index])
                pending[future] = next_index
                next_index += 1
            if not pending:
                break
            future = next(as_completed(pending))
            index = pending.pop(future)
            ordered[index] = future.result()  # re-raises worker exceptions
            completed += 1
            if progress is not None:
                progress(int(completed * 100 / total))
    except BrokenProcessPool:
        if not owns_pool:
            _discard_pool(pool)
        raise
    finally:
        if owns_pool:
            pool.shutdown(wait=True, cancel_futures=True)

    flat: list = []
    for chunk_result in ordered:
        if chunk_result:
            flat.extend(chunk_result)
    return flat
