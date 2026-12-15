"""Depiction cache keys — stable across row reorder and filters (P4.2).

A depiction is a function of ``(SMILES, DepictionSpec)`` and nothing else, so
its cache key must be too. Hashing the row index would break the moment a
filter or sort moved the row, so the key is derived from the *molecule text*
plus the spec:

- the SMILES is canonicalised first, so two spellings of one molecule share a
  cache entry;
- the spec is serialised with sorted fields, so spec field order is irrelevant;
- the RDKit version is mixed in, so an upgrade never serves stale drawings.

The same key therefore survives reorder, filter, and dedupe (invariant I11).
"""

from __future__ import annotations

import hashlib
import json

from rdkitai.engine.io_render import DepictionSpec


def canonical_smiles(smiles: str) -> str:
    """Return the canonical SMILES, or the input unchanged if it cannot parse.

    A depiction key must exist even for an unparseable string — the renderer
    draws an empty cell for it — so this never raises.
    """
    from rdkit import Chem

    if not smiles:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles.strip()
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:  # noqa: BLE001 — a bad SMILES must never break a key
        return smiles.strip()


def rdkit_version() -> str:
    """Return the RDKit version string (part of every depiction key)."""
    from rdkit import rdBase

    return rdBase.rdkitVersion


def depiction_key(smiles: str, spec: DepictionSpec | None = None) -> str:
    """Return the SHA-256 key for one depiction.

    Args:
        smiles: the molecule text (canonicalised internally).
        spec: the rendering spec; ``None`` means the default spec.

    Returns:
        A 64-character hex digest, stable for a given ``(molecule, spec)`` and
        independent of row position.
    """
    spec = spec or DepictionSpec()
    payload = {
        "smiles": canonical_smiles(smiles),
        "spec": spec.to_key_dict(),
        "rdkit": rdkit_version(),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
