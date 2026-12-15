"""Validate a built one-folder distribution before it is zipped (P8.7).

Run against the folder produced by ``win_dist/build_onefolder.ps1`` (Windows) or
``win_dist/build_onefolder.sh`` (Linux)::

    python scripts/check_release_bundle.py dist/MolForge

It checks what a recipient needs (executable, launcher, docs, deterministic
``build_info.json``) and that the first launch left no ``launcher_error.log``
behind. It does not launch the app: the clean-VM run stays human.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REQUIRED_DOCS = (
    "README.md",
    "PRIVACY.md",
    "CHEMISTRY_POLICY.md",
    "CHANGELOG.md",
    "LICENSE",
    "TESTING.md",
)
LAUNCHERS = ("Run MolForge.bat", "run_rdkitai.sh")
EXECUTABLES = ("MolForge.exe", "MolForge")
BUILD_INFO_KEYS = ("name", "version", "git_sha", "rdkit_version", "build_date")


def _find(bundle: Path, name: str) -> Path | None:
    """Return *name* at the bundle root or inside ``_internal/``.

    PyInstaller 6 puts ``datas`` under ``_internal/`` while the launchers stay at
    the root, so a checker that only looks at the root rejects a correct bundle.
    """
    for candidate in (bundle / name, bundle / "_internal" / name):
        if candidate.is_file():
            return candidate
    return None


def check(bundle: Path) -> list[str]:
    """Return a list of problems; empty means the bundle is shippable."""
    problems: list[str] = []
    if not bundle.is_dir():
        return [f"{bundle} is not a directory"]
    if not (bundle / "_internal").is_dir():
        problems.append("_internal/ is missing (the folder must be shipped whole)")
    if not any((bundle / name).is_file() for name in EXECUTABLES):
        problems.append(f"no executable ({', '.join(EXECUTABLES)})")
    if not any((bundle / name).is_file() for name in LAUNCHERS):
        problems.append(f"no launcher ({', '.join(LAUNCHERS)})")
    if (bundle / "MolForge.exe").is_file() and not (bundle / "molforge-cli.exe").is_file():
        problems.append("molforge-cli.exe is missing (Windows console companion)")
    for doc in REQUIRED_DOCS:
        if _find(bundle, doc) is None:
            problems.append(f"missing {doc}")

    info_path = _find(bundle, "build_info.json")
    if info_path is None:
        problems.append("missing build_info.json")
    else:
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.append(f"build_info.json is not valid JSON: {exc}")
        else:
            for key in BUILD_INFO_KEYS:
                if not info.get(key):
                    problems.append(f"build_info.json has no {key!r}")

    error_log = bundle / "launcher_error.log"
    if error_log.exists() and error_log.stat().st_size > 0:
        problems.append("launcher_error.log is not empty (the first launch failed)")

    # CPU-only build: a cupy* file means the build pulled GPU code.
    for path in bundle.rglob("*"):
        name = path.name.lower()
        if name.startswith("cupy") or "fpsim2_cuda" in name:
            problems.append(f"CPU-only build must not contain {path.relative_to(bundle)}")
            break
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="path to the built dist folder (e.g. dist/MolForge)")
    args = parser.parse_args(argv)
    problems = check(Path(args.bundle))
    if problems:
        print("bundle NOT shippable:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(f"bundle OK: {args.bundle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
