"""SMILES is the source of truth; RDKit Mols are derived (plan D5 / P2.1).

The Dataset no longer stores a parallel ``list[Mol]``: a 1M-row library would
hold every molecule twice. Instead, molecules are parsed on demand into a
small bounded LRU cache (for the rows a view is showing) and streamed in
chunks for bulk operations.

Rules
-----
- Never retain a full list of Mols beyond a single call.
- Never pass Mol objects across a process boundary — pass SMILES and parse in
  the worker (RDKit Mols are not picklable).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator
from typing import Any

DEFAULT_CHUNK_SIZE = 2000
DEFAULT_CACHE_SIZE = 512


def _atom_limit() -> int:
    """Configured ceiling on atoms per molecule (0 disables the guard, P8.3)."""
    from rdkitai.core.config import get_config

    return int(get_config().max_molecule_atoms)


def mol_from_smiles(smiles: Any):
    """Parse one SMILES into a Mol, or ``None`` (never raises).

    Molecules above ``config.max_molecule_atoms`` are treated as unparseable:
    RDKit's SMILES writer recurses per atom, so writing a multi-thousand-atom
    molecule overflows the C++ stack and kills the process outright.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if mol is None:
        return None
    limit = _atom_limit()
    if limit > 0 and mol.GetNumAtoms() > limit:
        return None
    return mol


class MolCache:
    """Bounded LRU cache of parsed molecules, keyed by row index."""

    def __init__(self, capacity: int = DEFAULT_CACHE_SIZE) -> None:
        self.capacity = max(0, capacity)
        self._items: OrderedDict[int, Any] = OrderedDict()

    def get(self, index: int, smiles: Any):
        if self.capacity == 0:
            return mol_from_smiles(smiles)
        hit = self._items.get(index)
        if hit is not None:
            self._items.move_to_end(index)
            return hit
        mol = mol_from_smiles(smiles)
        self._items[index] = mol
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)
        return mol

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


def iter_chunks(values: Iterable[Any], chunk_size: int = DEFAULT_CHUNK_SIZE) -> Iterator[list]:
    """Yield *values* in lists of at most *chunk_size*."""
    size = max(1, int(chunk_size))
    chunk: list = []
    for value in values:
        chunk.append(value)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def iter_mol_chunks(smiles: Iterable[Any], chunk_size: int = DEFAULT_CHUNK_SIZE) -> Iterator[list]:
    """Yield chunks of parsed molecules (``None`` for unparseable rows)."""
    for chunk in iter_chunks(smiles, chunk_size):
        yield [mol_from_smiles(s) for s in chunk]
