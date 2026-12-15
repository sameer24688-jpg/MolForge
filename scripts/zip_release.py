"""Zip a built one-folder bundle for sharing (P8.7).

    python scripts/zip_release.py dist/MolForge dist/MolForge-1.0.0rc1-win64-portable.zip

Entries are written with the bundle folder as their top-level prefix
(``MolForge/_internal/...``) and in sorted order, so the archive is easy to
inspect and reproducible apart from per-file timestamps.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def zip_bundle(
    bundle: Path,
    out: Path,
    arcname: str | None = None,
    *,
    compresslevel: int = 6,
) -> Path:
    """Zip every file under *bundle* into *out*; return the archive path."""
    root = Path(bundle).resolve()
    if not root.is_dir():
        raise SystemExit(f"error: {root} is not a directory")
    prefix = arcname or root.name
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    with zipfile.ZipFile(
        out, "w", compression=zipfile.ZIP_DEFLATED,
        compresslevel=compresslevel, allowZip64=True,
    ) as archive:
        for path in files:
            archive.write(path, f"{prefix}/{path.relative_to(root).as_posix()}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="built folder, e.g. dist/MolForge")
    parser.add_argument("out", help="destination .zip path")
    parser.add_argument(
        "--arcname", default=None, help="top-level name inside the zip (default: folder name)"
    )
    args = parser.parse_args(argv)
    archive = zip_bundle(Path(args.bundle), Path(args.out), args.arcname)
    megabytes = archive.stat().st_size / 1_048_576
    print(f"wrote {archive} ({megabytes:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
