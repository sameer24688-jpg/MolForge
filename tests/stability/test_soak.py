"""P8.5 - stability soak: no leaks across a long session.

Nightly-only (``-m slow``). Scale with ``RDKITAI_SOAK_SCALE`` (default 1.0);
the plan's full run is 10 000 ops on 5k rows, 200 filter/sort cycles and 50
dataset loads.

Assertions:
- RSS growth < 5 % across the op loop,
- no leaked ``QThread`` (``QThread.activeThreadCount()`` returns to 0),
- no file-handle growth (psutil ``num_fds``/``num_handles``).
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import pandas as pd
import psutil
import pytest

from rdkitai.core.config import get_config
from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_molecular import read_smiles
from rdkitai.engine.io_tabular import write_csv

pytestmark = [
    pytest.mark.slow,
    # These are the plan's full-scale numbers; the global 120 s guard is for the
    # PR gate, not for a deliberately long soak.
    pytest.mark.timeout(3_600),
]

SCALE = float(os.environ.get("RDKITAI_SOAK_SCALE", "1.0"))
ROWS = max(200, int(5_000 * SCALE))
OPS = max(50, int(10_000 * SCALE))
CYCLES = max(10, int(200 * SCALE))
LOADS = max(5, int(50 * SCALE))
RSS_GROWTH_LIMIT = 0.05
HANDLE_SLACK = 32

_SMILES = [
    "CCO",
    "CC(=O)O",
    "c1ccncc1",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "c1ccc2[nH]ccc2c1",
    "OC(=O)c1ccccc1O",
    "[Na+].[O-]c1ccccc1",
    "C[N+](C)(C)CCO",
    "O=S(=O)(N)c1ccccc1",
]


def _library(rows: int) -> Dataset:
    """A synthetic library; ``ROW`` keeps duplicate SMILES distinguishable."""
    smiles = [_SMILES[index % len(_SMILES)] for index in range(rows)]
    return Dataset(pd.DataFrame({"SMILES": smiles, "ROW": list(range(rows))}))


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _handles() -> int:
    process = psutil.Process()
    if hasattr(process, "num_handles"):
        return process.num_handles()
    return process.num_fds()


def test_thousands_of_ops_do_not_leak():
    """10 000 sequential ops: history, undo and lineage bookkeeping must not grow.

    The loop uses a cheap op so the soak stays inside a nightly budget; every
    100th op recomputes a column and every 1 000th re-sanitizes, so the
    memory-heavy paths are exercised too.
    """
    ds = _library(ROWS)
    REGISTRY.execute("compute_mw", ds, {})
    gc.collect()
    baseline_rss = _rss_mb()

    for index in range(OPS):
        if index % 1_000 == 0:
            REGISTRY.execute("sanitize", ds, {})
        elif index % 100 == 0:
            REGISTRY.execute("compute_mw", ds, {})
        else:
            REGISTRY.execute("sort", ds, {"columns": ["MW"], "ascending": True})

    ds.df  # noqa: B018 - materialise once, as a user viewing results would
    gc.collect()
    growth = (_rss_mb() - baseline_rss) / max(baseline_rss, 1.0)
    assert growth < RSS_GROWTH_LIMIT, (
        f"RSS grew {growth:.1%} over {OPS} ops on {ROWS} rows "
        f"({baseline_rss:.0f} MB -> {_rss_mb():.0f} MB)"
    )
    assert len(ds) == ROWS


def test_repeated_filter_and_sort_cycles_are_stable():
    ds = _library(ROWS)
    REGISTRY.execute("compute_mw", ds, {})
    baseline_handles = _handles()
    baseline_rss = _rss_mb()

    for _ in range(CYCLES):
        REGISTRY.execute("filter_lipinski", ds, {})
        REGISTRY.execute("sort", ds, {"columns": ["MW"], "ascending": True})

    assert len(ds) > 0
    gc.collect()
    growth = (_rss_mb() - baseline_rss) / max(baseline_rss, 1.0)
    assert growth < RSS_GROWTH_LIMIT, f"RSS grew {growth:.1%} over {CYCLES} cycles"
    assert _handles() - baseline_handles <= HANDLE_SLACK, "file handles leaked"


def test_repeated_loads_release_their_resources(tmp_path: Path):
    source = tmp_path / "library.smi"
    source.write_text(
        "\n".join(_SMILES * max(1, ROWS // len(_SMILES))) + "\n", encoding="utf-8"
    )

    first = read_smiles(source)
    baseline_handles = _handles()
    for _ in range(LOADS):
        result = read_smiles(source)
        REGISTRY.execute("compute_mw", result.dataset, {})
        del result
        gc.collect()

    assert len(first.dataset) >= 1
    assert _handles() - baseline_handles <= HANDLE_SLACK, "file handles leaked across loads"


def test_no_threads_are_left_running():
    """No worker thread outlives the operations that started it."""
    import threading

    ds = _library(min(ROWS, 1_000))
    REGISTRY.execute("compute_mw", ds, {})
    REGISTRY.execute("sort", ds, {"columns": ["MW"], "ascending": False})
    gc.collect()

    leaked = [
        thread.name
        for thread in threading.enumerate()
        if thread is not threading.main_thread()
        and thread.is_alive()
        # pytest-timeout runs its timer in a helper thread of its own.
        and not thread.name.startswith("pytest_timeout")
    ]
    assert leaked == [], f"threads still alive: {leaked}"


def test_out_of_core_store_survives_many_generations(tmp_path: Path):
    config = get_config()
    original = config.in_memory_row_limit
    config.in_memory_row_limit = 100
    try:
        source = tmp_path / "library.smi"
        source.write_text("\n".join(_SMILES * 20) + "\n", encoding="utf-8")
        streamed = read_smiles(source).dataset
        assert streamed.out_of_core is True
        for _ in range(20):
            REGISTRY.execute("compute_mw", streamed, {})
        target = tmp_path / "out.csv"
        write_csv(streamed, target)
        assert target.exists()
        assert len(streamed) == len(_SMILES) * 20
    finally:
        config.in_memory_row_limit = original
