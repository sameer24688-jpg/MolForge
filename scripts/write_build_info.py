"""Write ``build_info.json`` for a distribution (P8.8).

Two builds from the same lockfile must produce an identical file, so the build
date is never ``now()``: it comes from ``SOURCE_DATE_EPOCH`` when set, else from
the git commit date, and only falls back to "unknown" outside a git checkout.

    python scripts/write_build_info.py --out dist/MolForge/build_info.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _iso(seconds: int | None) -> str:
    if seconds is None:
        return ""
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="seconds")


def _source_date_epoch() -> int | None:
    import os

    raw = os.environ.get("SOURCE_DATE_EPOCH")
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def build_info() -> dict[str, str]:
    """Deterministic build metadata (no timestamps from the clock)."""
    from rdkit import rdBase

    from rdkitai.diagnostics import versions

    epoch = _source_date_epoch()
    commit_date = None
    if epoch is None:
        raw = _git("show", "-s", "--format=%ct", "HEAD")
        commit_date = int(raw) if raw.isdigit() else None
        epoch = commit_date
    data = versions()
    return {
        "name": "rdkitai",
        "version": data.get("rdkitai") or "unknown",
        "git_sha": _git("rev-parse", "HEAD") or "unknown",
        "git_dirty": "true" if _git("status", "--porcelain") else "false",
        "commit_date": _iso(commit_date),
        "build_date": _iso(epoch),
        "python": data.get("python") or "",
        "rdkit_version": rdBase.rdkitVersion,
        "rdkit_build": rdBase.rdkitBuild,
        "platform": data.get("platform") or "",
        "machine": data.get("machine") or "",
        "fpsim2": data.get("FPSim2") or "",
        "pyarrow": data.get("pyarrow") or "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(ROOT / "build_info.json"),
        help="destination path (default: ./build_info.json)",
    )
    args = parser.parse_args(argv)
    payload = build_info()
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
