""".txt disambiguation — sniff content, never trust the extension.

``sniff_txt`` reads the first 100 non-blank, non-comment lines and decides
whether the file is a SMILES list, a Python ``requirements.txt``, or unknown.
"""

from __future__ import annotations

import re
from pathlib import Path

_REQ_PATTERN = re.compile(r"^[A-Za-z0-9._-]+\s*(==|>=|<=|~=|>|<)")


def _try_parse_smiles(smiles: str) -> bool:
    """Return True if *smiles* parses via RDKit's MolFromSmiles."""
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles.strip())
        return mol is not None
    except Exception:
        return False


def sniff_txt(path: str | Path) -> str:
    """Classify a ``.txt`` file as ``"smiles_list"``, ``"requirements"``, or ``"unknown"``.

    Algorithm (see BUILD_PLAN §2.1):
      1. Read up to the first 100 non-blank, non-``#``-comment lines.
      2. If >= 90% parse via ``Chem.MolFromSmiles``  → ``"smiles_list"``
      3. If >= 50% match ``pkg==ver`` / ``pkg>=ver`` → ``"requirements"``
      4. Otherwise                                      → ``"unknown"``
    """
    path = Path(path)

    lines: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            lines.append(stripped)
            if len(lines) >= 100:
                break

    if not lines:
        return "unknown"

    n = len(lines)

    # SMILES check
    smiles_ok = sum(1 for line in lines if _try_parse_smiles(line))
    if smiles_ok / n >= 0.9:
        return "smiles_list"

    # Requirements check
    req_ok = sum(1 for line in lines if _REQ_PATTERN.match(line))
    if req_ok / n >= 0.5:
        return "requirements"

    return "unknown"
