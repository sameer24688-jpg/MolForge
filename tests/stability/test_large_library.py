"""P6.2/P6.3 — large-library ingest and export stay inside a memory budget.

Nightly-only (``-m slow``). The default run is 300 000 rows so it stays usable
on a developer machine; set ``RDKITAI_STRESS_ROWS=1000000`` to run the plan's
1 M-row budget (§6.4: < 6 GB peak RSS).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import psutil
import pytest

from rdkitai.core.config import get_config
from rdkitai.engine.io_molecular import read_smiles
from rdkitai.engine.io_tabular import write_csv

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

pytestmark = pytest.mark.slow

ROWS = int(os.environ.get("RDKITAI_STRESS_ROWS", "300000"))
#: §6.4 budget: 6 GB for 1 M rows, scaled and floored for smaller runs.
RSS_BUDGET_MB = max(1_200.0, 6_000.0 * ROWS / 1_000_000)
CHUNK = 50_000


def _peak_rss_mb() -> float:
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None) or info.rss
    return peak / (1024 * 1024)


def _write_library(path, rows: int) -> None:
    from scripts.make_test_library import DEFAULT_SEED, generate_smiles

    smiles = generate_smiles(rows, DEFAULT_SEED)
    path.write_text("\n".join(smiles) + "\n", encoding="utf-8")


def test_large_smiles_load_and_export(tmp_path):
    path = tmp_path / "library.smi"
    _write_library(path, ROWS)

    config = get_config()
    saved = (config.in_memory_row_limit, config.max_rows)
    # Force the spill path even when the run is scaled down.
    config.in_memory_row_limit = max(1, ROWS // 2)
    config.max_rows = max(1_000_000, ROWS)
    try:
        ticks: list[int] = []
        result = read_smiles(path, chunk_rows=CHUNK, progress=ticks.append)
        dataset = result.dataset
    finally:
        config.in_memory_row_limit, config.max_rows = saved

    assert result.n_failed == 0
    assert len(dataset) == ROWS
    assert dataset.out_of_core is True
    assert ticks == sorted(ticks) and ticks[-1] == ROWS
    assert len(ticks) == (ROWS + CHUNK - 1) // CHUNK

    # Export streams from the store: no materialisation, same row count.
    target = tmp_path / "out.csv"
    assert write_csv(dataset, target) == ROWS
    assert dataset.out_of_core is True
    with target.open(encoding="utf-8") as handle:
        lines = sum(1 for _ in handle)
    assert lines == ROWS + 1

    peak_mb = _peak_rss_mb()
    assert peak_mb < RSS_BUDGET_MB, f"peak RSS {peak_mb:.0f} MB > {RSS_BUDGET_MB:.0f} MB"

    dataset.close_store()


def test_filter_and_sort_stay_out_of_core(tmp_path):
    from rdkitai.engine import REGISTRY

    path = tmp_path / "library.smi"
    _write_library(path, min(ROWS, 60_000))

    config = get_config()
    saved = config.in_memory_row_limit
    config.in_memory_row_limit = 10_000
    try:
        dataset = read_smiles(path, chunk_rows=CHUNK).dataset
    finally:
        config.in_memory_row_limit = saved

    assert dataset.out_of_core is True
    REGISTRY.execute("filter_valid", dataset, {})
    REGISTRY.execute("compute_mw", dataset, {})
    REGISTRY.execute("filter_numeric_range", dataset, {"column": "MW", "min": 50})
    REGISTRY.execute("sort", dataset, {"columns": "MW", "ascending": False})
    assert dataset.out_of_core is True
    values = dataset.column("MW").tolist()
    assert values == sorted(values, reverse=True)
    dataset.close_store()
