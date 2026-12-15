"""Regenerate ``tests/regression/baseline.json`` (P8.4).

The baseline is produced by the golden test module itself, so the pinned values
and the assertions can never drift apart. Run this only when a chemistry change
is intended and reviewed:

    python scripts/make_chemistry_baseline.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    env = dict(os.environ)
    env["RDKITAI_UPDATE_BASELINE"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/regression/test_golden.py", "-q"],
        cwd=ROOT,
        env=env,
    )
    if result.returncode != 0:
        return result.returncode
    print(f"baseline written: {ROOT / 'tests' / 'regression' / 'baseline.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
