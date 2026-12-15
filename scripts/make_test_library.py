"""Generate a deterministic SMILES library for performance and soak tests.

The same ``--rows`` and ``--seed`` produce byte-identical output on every
machine and Python version — no wall-clock, no network, no unseeded RNG.

Usage:
    python scripts/make_test_library.py --rows 10000 -o tests/fixtures/library_10k.smi
    python scripts/make_test_library.py --rows 1000000 -o library_1m.smi

``library_1m.smi`` is generated on demand and is never committed.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

DEFAULT_SEED = 0

# A fixed pool of diverse, valid drug-like SMILES. Sampling is deterministic
# (seeded), so every library is a pure function of (rows, seed).
_POOL: list[str] = [
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "CCN(CC)CC",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "O=C(O)c1ccccc1O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(=O)Nc1ccc(cc1)O",
    "C1CCCCC1",
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "CCCCCCCC",
    "CC(C)C",
    "CCCl",
    "CCBr",
    "CCOCC",
    "CC(=O)OC(C)=O",
    "CC(=O)N(C)C",
    "CC(N)Cc1ccccc1",
    "NCCc1ccc(cc1)O",
    "COc1ccc(cc1)C(=O)O",
    "Clc1ccccc1",
    "Fc1ccccc1F",
    "Brc1ccc(cc1)C",
    "O=[N+]([O-])c1ccccc1",
    "Nc1ccccc1",
    "Cc1ccccc1",
    "CCc1ccccc1CC",
    "C(Cc1ccccc1)N",
    "OC(C(=O)O)C",
    "C(C(=O)O)N",
    "SCCS",
    "CSCCC(=O)O",
    "C1COCCO1",
    "C1CCNCC1",
    "c1ccncc1",
    "c1ncccc1",
    "CN1CCCCC1",
    "CC(C)CO",
    "CC(C)C(=O)O",
    "CC=C",
    "C#CC",
    "c1ccc(cc1)c1ccccc1",
    "COC(=O)C1=CC=CC=C1C(=O)O",
    "CC(=O)c1ccccc1",
    "CCOC(=O)C",
    "CCN(CC)C(=O)N(CC)CC",
    "Cc1c(C)cccc1",
    "O=C1CCCCC1",
    "C1CC1",
    "C1CCC1",
]


def generate_smiles(rows: int, seed: int = DEFAULT_SEED) -> list[str]:
    """Return ``rows`` valid SMILES, deterministic for a given seed."""
    if rows < 0:
        raise ValueError(f"rows must be >= 0, got {rows}")
    rng = random.Random(seed)
    return [_POOL[rng.randrange(len(_POOL))] for _ in range(rows)]


def write_library(path: str | Path, rows: int, seed: int = DEFAULT_SEED) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(generate_smiles(rows, seed)) + ("\n" if rows else "")
    path.write_text(text, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a deterministic SMILES library.")
    parser.add_argument("--rows", type=int, default=10_000, help="number of SMILES rows")
    parser.add_argument("-o", "--output", required=True, help="output .smi path")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    out = write_library(args.output, args.rows, args.seed)
    print(f"wrote {args.rows} SMILES -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
