"""P0.5 — baseline performance harness.

Measures, for 1k / 10k / 100k rows: load time, all-descriptor time
(``n_jobs=1``), ECFP4-2048 generation time, one-query Tanimoto at 0.7, and
peak working set. Writes ``tests/performance/baseline.json``.

Budgets (plan §6.4) are enforced in later phases; this step only records the
committed baseline. Everything is deterministic — the library is generated
with a fixed seed and no benchmark reaches the network.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import pandas as pd  # noqa: E402
from make_test_library import DEFAULT_SEED, generate_smiles  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

from rdkitai.engine import REGISTRY  # noqa: E402
from rdkitai.engine.dataset import Dataset  # noqa: E402
from rdkitai.engine.io_molecular import read_smiles  # noqa: E402

pytestmark = pytest.mark.perf

PERF_DIR = Path(__file__).resolve().parent
BASELINE = PERF_DIR / "baseline.json"
SIZES = [1_000, 10_000, 100_000]
QUERY = "CCO"


def _descriptor_op_names() -> list[str]:
    names: list[str] = []
    for category, ops in REGISTRY.categories().items():
        if category == "descriptors":
            names.extend(ops)
    return sorted(names)


def _peak_rss_mb() -> float:
    process = psutil.Process()
    try:
        info = process.memory_info()
        peak = getattr(info, "peak_wset", None)
        if peak is None:
            peak = getattr(info, "rss", 0)
    except Exception:  # noqa: BLE001 — psutil may not expose peak on every OS
        peak = 0
    return round(peak / (1024 * 1024), 1)


def _time(fn) -> float:
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def _measure_size(rows: int) -> dict[str, float | int]:
    smiles = generate_smiles(rows, DEFAULT_SEED)
    descriptor_names = _descriptor_op_names()

    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "library.smi"
        lib.write_text("\n".join(smiles) + "\n", encoding="utf-8")

        load_s = _time(lambda: read_smiles(lib))
        ds = read_smiles(lib).dataset

        def run_descriptors() -> None:
            for name in descriptor_names:
                REGISTRY.execute(name, ds, {})

        descriptors_s = _time(run_descriptors)

        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        ecfp4_s = _time(
            lambda: [generator.GetFingerprint(m) if m is not None else None for m in ds.mols]
        )

        # Reuse the already-parsed mols: the constructor copies the list but
        # shares the underlying Mol objects, so the Tanimoto timing excludes
        # re-parsing 100k SMILES.
        fresh = Dataset(pd.DataFrame({"SMILES": smiles}), smiles_col="SMILES")
        tanimoto_s = _time(
            lambda: REGISTRY.execute(
                "filter_similarity", fresh, {"query": QUERY, "threshold": 0.7}
            )
        )

    return {
        "load_s": round(load_s, 3),
        "descriptors_39_s_n_jobs_1": round(descriptors_s, 3),
        "ecfp4_s": round(ecfp4_s, 3),
        "tanimoto_0.7_s": round(tanimoto_s, 3),
        "peak_rss_mb": _peak_rss_mb(),
    }


@pytest.mark.timeout(1800)
def test_record_baseline():
    results: dict = {
        "generated_at": datetime.now(UTC).isoformat(),
        "rdkit_version": Chem.rdBase.rdkitVersion,
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "cpu_count": os.cpu_count(),
        "seed": DEFAULT_SEED,
        "query": QUERY,
        "descriptor_count": len(_descriptor_op_names()),
        "rows": {},
    }
    for n in SIZES:
        results["rows"][str(n)] = _measure_size(n)

    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    assert BASELINE.exists()
