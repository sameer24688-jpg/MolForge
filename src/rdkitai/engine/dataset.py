"""Immutable-operation-history Dataset backed by a pandas DataFrame.

SMILES is the single source of truth (plan D5 / P2.1): RDKit molecules are
derived on demand through a bounded LRU cache or streamed in chunks, so a
large library is never stored twice. Every mutation records a provenance entry
so the full pipeline is traceable and reproducible.

Derived columns carry lineage (P2.7): who computed them, with which params,
against which SMILES digest. A molecule transform either invalidates or
recomputes them according to ``config.lineage_on_transform``, so a stale
descriptor can never be mistaken for a current one.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from rdkitai.engine.store import ChunkStore

# Sentinel for "no SMILES column" or "mol creation failed"
_MOL_SENTINEL = object()

#: Provenance keys used to carry metadata through the 4-tuple undo snapshot.
_LINEAGE_PROVENANCE_KEY = "_lineage"
_SMILES_COL_PROVENANCE_KEY = "_smiles_col"


def smiles_digest(smiles: Iterable[Any]) -> str:
    """Stable digest of a SMILES sequence in row order (lineage guard)."""
    digest = hashlib.sha256()
    for value in smiles:
        digest.update(b"\x1f")
        digest.update(("" if value is None else str(value)).encode("utf-8"))
    return digest.hexdigest()


@dataclass
class ColumnLineage:
    """Where a derived column came from (P2.7).

    ``smiles_hash`` is the digest of the SMILES column at computation time;
    it is refreshed by row-only operations (filter/sort) and deliberately left
    untouched by molecule transforms, where ``stale`` carries the warning.
    """

    column: str
    dataset_uid: str
    smiles_hash: str
    op: str
    params: dict[str, Any] = field(default_factory=dict)
    stale: bool = False
    stale_reason: str = ""

    def copy(self) -> ColumnLineage:
        return replace(self, params=dict(self.params))

    def as_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "dataset_uid": self.dataset_uid,
            "smiles_hash": self.smiles_hash,
            "op": self.op,
            "params": dict(self.params),
            "stale": self.stale,
            "stale_reason": self.stale_reason,
        }


@dataclass(frozen=True)
class Operation:
    """One entry in the Dataset's append-only history."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    n_before: int = 0
    n_after: int = 0
    input_params: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"Operation({self.name!r}, {self.n_before}→{self.n_after} rows"
            f"{', ' + str(self.params) if self.params else ''})"
        )


class Dataset:
    """Immutable-history dataset over an in-memory frame or a chunked store.

    Access patterns
    ---------------
    - ``df`` → the pandas DataFrame. For an out-of-core dataset this
      **materialises** the store into memory (once) and reports a warning;
      use :meth:`iter_chunks` / :meth:`column` / :meth:`iter_rows` to stay
      streaming (P6.1).
    - ``mols`` → derived molecule list (also materialising).
    - ``iter_chunks`` → bounded streaming over rows, in both modes.
    - ``history`` → the append-only operation log, **never truncated**.
    - ``provenance`` → dict of file origins and timestamps.
    """

    __slots__ = (
        "_df",
        "_store",
        "_warnings",
        "_history",
        "_provenance",
        "_uid",
        "_row_ids",
        "_next_row_id",
        "_mol_cache",
        "_smiles_col",
        "_lineage",
        "_digest_cache",
        "_lineage_recompute",
        "_owner_thread",
    )

    def __init__(
        self,
        df: pd.DataFrame | None = None,
        mols: list | None = None,
        smiles_col: str = "SMILES",
    ) -> None:
        from rdkitai.core.config import get_config
        from rdkitai.engine.molecules import MolCache

        self._df: pd.DataFrame = df.copy() if df is not None else pd.DataFrame()
        self._store: ChunkStore | None = None
        self._warnings: list[str] = []
        self._uid: str = str(uuid.uuid4())
        self._smiles_col: str = smiles_col
        n = len(self._df)

        # ``mols`` is accepted for backwards compatibility only: molecules are
        # derived from SMILES (P2.1). Validate the length, then discard.
        if mols is not None and len(mols) != n:
            raise ValueError(f"Mols list length ({len(mols)}) != DataFrame rows ({n})")

        self._row_ids: list[int] = list(range(n))
        self._next_row_id: int = n
        self._mol_cache = MolCache(get_config().mol_cache_size)
        self._history: list[Operation] = []
        self._provenance: dict[str, Any] = {}
        self._lineage: dict[str, ColumnLineage] = {}
        self._digest_cache: str | None = None
        self._lineage_recompute = False
        self._owner_thread: int | None = None

    # ------------------------------------------------------------------
    # Out-of-core construction (P6.1)
    # ------------------------------------------------------------------
    @classmethod
    def from_store(
        cls,
        store: ChunkStore,
        smiles_col: str = "SMILES",
        warnings: Iterable[str] | None = None,
    ) -> Dataset:
        """Build a Dataset over an existing chunk store."""
        from rdkitai.core.config import get_config
        from rdkitai.engine.molecules import MolCache

        dataset = cls.__new__(cls)
        dataset._df = pd.DataFrame()
        dataset._store = store
        dataset._warnings = list(warnings or [])
        dataset._uid = str(uuid.uuid4())
        dataset._smiles_col = smiles_col
        dataset._row_ids = []
        dataset._next_row_id = 0
        dataset._mol_cache = MolCache(get_config().mol_cache_size)
        dataset._history = []
        dataset._provenance = {}
        dataset._lineage = {}
        dataset._digest_cache = None
        dataset._lineage_recompute = False
        dataset._owner_thread = None
        dataset._sync_row_ids()
        return dataset

    @property
    def out_of_core(self) -> bool:
        """True while the rows live in the chunk store, not in memory."""
        return self._store is not None

    @property
    def store(self) -> ChunkStore | None:
        return self._store

    @property
    def warnings(self) -> list[str]:
        """Non-fatal load warnings (size guardrails, materialisation)."""
        return list(self._warnings)

    def close_store(self) -> None:
        """Release the store's temporary files (discards any undo snapshots).

        Safe to call when the dataset is being discarded; the generations are
        otherwise removed automatically when the last handle is collected.
        """
        if self._store is not None:
            self._store.cleanup()
            self._store = None
            self._df = pd.DataFrame(columns=self._df.columns)

    def add_warning(self, message: str) -> None:
        if message and message not in self._warnings:
            self._warnings.append(message)

    def bind_owner_thread(self, thread_id: int | None = None) -> Dataset:
        """Bind mutations to one thread when debug checking is enabled."""
        self._owner_thread = threading.get_ident() if thread_id is None else int(thread_id)
        return self

    def _assert_owner_thread(self) -> None:
        if self._owner_thread is None:
            return
        debug = os.environ.get("RDKITAI_DEBUG_THREADS", "")
        try:
            from rdkitai.core.config import get_config
            debug = debug or ("1" if get_config().ui_debug else "")
        except Exception:
            pass
        if debug and threading.get_ident() != self._owner_thread:
            raise RuntimeError(
                f"Dataset mutation from thread {threading.get_ident()} "
                f"(owner {self._owner_thread})"
            )

    @property
    def df(self) -> pd.DataFrame:
        if self._store is not None:
            frame = self._store.materialise()
            self.add_warning(
                f"Loaded {len(frame):,} rows from the out-of-core store into memory"
            )
            self._df = frame
            self._store = None
        return self._df

    @property
    def smiles_col(self) -> str:
        return self._smiles_col

    def _sync_row_ids(self) -> None:
        if self._store is None:
            return
        ids = self._store.row_ids[self._store._output_indices()]
        self._row_ids = [int(value) for value in ids]
        if self._row_ids:
            self._next_row_id = max(self._next_row_id, max(self._row_ids) + 1)

    def smiles_list(self) -> list:
        """Return the SMILES column as a plain list (input for chunking)."""
        if self._store is not None:
            if self._smiles_col not in self._store.columns:
                return []
            return [str(value) for value in self._store.column(self._smiles_col).tolist()]
        if self._smiles_col not in self._df.columns:
            return []
        return self._df[self._smiles_col].tolist()

    def iter_smiles(self) -> list:
        """All SMILES, in row order (P2.1 chunk input)."""
        return self.smiles_list()

    def iter_smiles_chunks(self, chunk_size: int | None = None):
        """Yield chunks of SMILES (P2.1); streaming when out-of-core."""
        from rdkitai.core.config import get_config
        from rdkitai.engine.molecules import iter_chunks

        size = chunk_size or get_config().chunk_size
        return iter_chunks(self.smiles_list(), size)

    def iter_mol_chunks(self, chunk_size: int | None = None):
        """Yield chunks of derived molecules (parse in the worker, not here)."""
        from rdkitai.core.config import get_config
        from rdkitai.engine.molecules import iter_mol_chunks

        size = chunk_size or get_config().chunk_size
        return iter_mol_chunks(self.smiles_list(), size)

    def iter_chunks(
        self,
        columns: Iterable[str] | None = None,
        chunk_size: int | None = None,
    ) -> Iterator[pd.DataFrame]:
        """Yield rows in bounded chunks, in row order, without materialising."""
        from rdkitai.core.config import get_config

        size = chunk_size or get_config().chunk_size
        if self._store is not None:
            yield from self._store.iter_chunks(columns, chunk_size=size)
            return
        names = list(columns) if columns is not None else list(self._df.columns)
        for start in range(0, len(self._df), size):
            yield self._df.iloc[start : start + size][names].reset_index(drop=True)

    def iter_rows(
        self, columns: Iterable[str] | None = None, limit: int | None = None
    ) -> Iterator[dict[str, Any]]:
        """Yield row dicts in order, streaming (used by report/contact sheets)."""
        emitted = 0
        names = list(columns) if columns is not None else None
        for chunk in self.iter_chunks(names):
            names_here = list(chunk.columns) if names is None else names
            for record in chunk.itertuples(index=False):
                if limit is not None and emitted >= limit:
                    return
                yield dict(zip(names_here, record, strict=False))
                emitted += 1

    def row(self, index: int) -> dict[str, Any]:
        """One row as a dict, reading at most one chunk when out-of-core."""
        if self._store is not None:
            return self._store.row(index)
        record = self._df.iloc[index]
        return {name: record[name] for name in self._df.columns}

    def column(self, name: str) -> pd.Series:
        """One column in row order (column projection when out-of-core)."""
        if self._store is not None:
            return self._store.column(name)
        if name not in self._df.columns:
            raise KeyError(name)
        return self._df[name].reset_index(drop=True)

    def smiles_at(self, index: int) -> Any:
        """One SMILES by row, reading a single chunk when out-of-core."""
        if self._store is not None:
            return self._store.value_at(self._smiles_col, index)
        if self._smiles_col not in self._df.columns:
            return None
        return self._df[self._smiles_col].iloc[index]

    def mol_at(self, index: int):
        """Parse (and LRU-cache) the molecule for one row."""
        return self._mol_cache.get(index, self.smiles_at(index))

    @property
    def mols(self) -> list:
        """Derived molecule list — compatibility accessor; do not retain it."""
        smiles = self.smiles_list()
        if not smiles:
            return [None] * len(self)
        cache = self._mol_cache
        return [cache.get(index, smile) for index, smile in enumerate(smiles)]

    @property
    def row_ids(self) -> list[int]:
        """Stable identifiers that follow rows through filters and sorts."""
        return list(self._row_ids)

    def _clear_mol_cache(self) -> None:
        self._mol_cache.clear()

    @property
    def history(self) -> tuple[Operation, ...]:
        return tuple(self._history)

    @property
    def provenance(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self._provenance.items()
            if key not in (_LINEAGE_PROVENANCE_KEY, _SMILES_COL_PROVENANCE_KEY)
        }

    @property
    def uid(self) -> str:
        """Stable identifier for this dataset instance (keys the FP sidecar)."""
        return self._uid

    # ------------------------------------------------------------------
    # Derived-column lineage (P2.7)
    # ------------------------------------------------------------------
    def _current_smiles_digest(self, *, force: bool = False) -> str:
        if force or self._digest_cache is None:
            self._digest_cache = smiles_digest(self.smiles_list())
        return self._digest_cache

    def smiles_digest(self) -> str:
        """Digest of the current SMILES column in row order (index cache key)."""
        return self._current_smiles_digest()

    def _record_lineage(
        self,
        column: str,
        op: str,
        params: dict[str, Any] | None,
        *,
        smiles_hash: str | None = None,
    ) -> None:
        if column == self._smiles_col:
            return
        self._lineage[column] = ColumnLineage(
            column=column,
            dataset_uid=self._uid,
            smiles_hash=smiles_hash or self._current_smiles_digest(),
            op=op,
            params=dict(params or {}),
        )

    def mark_derived(
        self,
        columns: Iterable[str],
        op: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Record lineage for columns produced by *op* (P2.7)."""
        digest = self._current_smiles_digest()
        for column in columns:
            self._record_lineage(column, op, params, smiles_hash=digest)

    @property
    def lineage(self) -> dict[str, ColumnLineage]:
        """Lineage per derived column, as independent copies."""
        return {name: entry.copy() for name, entry in self._lineage.items()}

    def lineage_for(self, column: str) -> ColumnLineage | None:
        entry = self._lineage.get(column)
        return entry.copy() if entry is not None else None

    def stale_columns(self) -> list[str]:
        """Derived columns explicitly marked stale by a molecule transform."""
        available = set(self.columns)
        return sorted(
            column
            for column, entry in self._lineage.items()
            if entry.stale and column in available
        )

    def verify_lineage(self) -> list[str]:
        """Columns whose recorded SMILES digest no longer matches the data.

        This also catches a direct ``df`` mutation that bypassed the Dataset
        API; it is O(rows) and therefore intended for export/verification, not
        per-cell painting.
        """
        if not self._lineage:
            return []
        digest = smiles_digest(self.smiles_list())
        available = set(self.columns)
        return sorted(
            column
            for column, entry in self._lineage.items()
            if column in available and entry.smiles_hash != digest
        )

    def stale_warning(self) -> str:
        """Human-readable export warning, or ``""`` when everything is current."""
        stale = self.stale_columns()
        if not stale:
            return ""
        return (
            "Stale derived columns (molecules changed after they were computed): "
            + ", ".join(stale)
        )

    def failures(self) -> list[dict[str, Any]]:
        """Every triage record in the session history, in op order (P2.6)."""
        from rdkitai.engine.transaction import failure_rows

        return failure_rows(self)

    def export_failures(self, path: Any) -> int:
        """Write ``*.failures.csv``; returns the number of rows written."""
        from rdkitai.engine.transaction import write_failures_csv

        return write_failures_csv(self, path)

    @property
    def derived_columns(self) -> list[str]:
        """Names of columns whose lineage is recorded (P2.7)."""
        available = set(self.columns)
        return sorted(column for column in self._lineage if column in available)

    def drop_lineage(self, column: str) -> None:
        self._lineage.pop(column, None)

    def rename_lineage(self, old: str, new: str) -> None:
        entry = self._lineage.pop(old, None)
        if entry is not None:
            entry.column = new
            self._lineage[new] = entry

    def _mark_lineage_stale(
        self, reason: str, columns: Iterable[str] | None = None
    ) -> None:
        targets = set(columns) if columns is not None else set(self._lineage)
        for column in targets:
            entry = self._lineage.get(column)
            if entry is not None:
                entry.stale = True
                entry.stale_reason = reason

    def _refresh_lineage(self) -> None:
        """Row-only changes (filter/sort): the same molecules, a new layout."""
        if not self._lineage:
            return
        self._digest_cache = None
        digest = self._current_smiles_digest()
        available = set(self.columns)
        for entry in self._lineage.values():
            if entry.column in available:
                entry.smiles_hash = digest

    def _on_molecules_transformed(self, reason: str) -> None:
        """Apply ``config.lineage_on_transform`` after the structures change."""
        self._digest_cache = None
        if not self._lineage:
            return
        from rdkitai.core.config import get_config

        if get_config().lineage_on_transform == "recompute":
            self._recompute_lineage(reason)
        else:
            self._mark_lineage_stale(reason)

    def _recompute_lineage(self, reason: str) -> None:
        """Re-run each derived column's recorded op once (policy: recompute)."""
        if self._lineage_recompute:
            return
        from rdkitai.engine.registry import REGISTRY
        from rdkitai.engine.transaction import run_atomic

        groups: dict[tuple[str, str], tuple[str, dict[str, Any], list[str]]] = {}
        available = set(self.columns)
        for column, entry in list(self._lineage.items()):
            if column not in available:
                continue
            try:
                key = (entry.op, json.dumps(entry.params, sort_keys=True, default=str))
            except TypeError:
                key = (entry.op, repr(entry.params))
            op_name, params, columns = groups.setdefault(
                key, (entry.op, dict(entry.params), [])
            )
            columns.append(column)
        if not groups:
            return

        self._lineage_recompute = True
        try:
            for op_name, params, columns in groups.values():
                try:
                    op = REGISTRY.get(op_name)
                    if op.row_producing or op.output != "frame":
                        raise ValueError(f"{op_name!r} is not a row-preserving column op")
                    # Inner transaction: a failed refresh cannot leave a
                    # half-written column behind.
                    before = len(self._history)
                    run_atomic(self, op.handler, dict(params))
                    new_entries = len(self._history) - before
                    if new_entries > 0:
                        # Recompute entries replay with their own params, not
                        # the outer transform's.
                        self.annotate_last(
                            new_entries, dict(params), name=op_name
                        )
                except Exception:  # noqa: BLE001 — a failed refresh must stay visible
                    self._mark_lineage_stale(reason, columns)
                    continue
                digest = self._current_smiles_digest(force=True)
                for column in columns:
                    entry = self._lineage.get(column)
                    if entry is not None:
                        entry.stale = False
                        entry.stale_reason = ""
                        entry.smiles_hash = digest
        finally:
            self._lineage_recompute = False

    def _invalidate_fingerprints(self) -> None:
        """Drop cached fingerprints — rows or molecules changed."""
        from rdkitai.engine.fp.store import fp_store

        fp_store.invalidate(self._uid)

    def __len__(self) -> int:
        return self._store.n_rows if self._store is not None else len(self._df)

    @property
    def columns(self) -> list[str]:
        if self._store is not None:
            return self._store.columns
        return list(self._df.columns)

    def __repr__(self) -> str:
        mode = "out-of-core" if self._store is not None else "in-memory"
        return (
            f"Dataset({len(self)} rows, {len(self._history)} ops, "
            f"cols={self.columns}, {mode})"
        )

    # ------------------------------------------------------------------
    # Mutations (every one records an Operation)
    # ------------------------------------------------------------------
    def _record(self, name: str, n_before: int, **params: Any) -> None:
        self._assert_owner_thread()
        self._history.append(
            Operation(
                name=name,
                params=params or {},
                n_before=n_before,
                n_after=len(self),
            )
        )

    def annotate_last(
        self,
        n: int,
        input_params: dict[str, Any],
        *,
        name: str | None = None,
    ) -> None:
        """Stamp the most recent *n* history entries with their input params.

        ``input_params`` are the validated caller-supplied parameters, kept
        separate from the output metadata recorded in ``params`` so that a
        plan can be replayed exactly. Pass *name* to leave entries produced by
        an inner op (for example a lineage recompute) alone.
        """
        start = max(0, len(self._history) - n)
        for i in range(start, len(self._history)):
            op = self._history[i]
            if name is not None and op.name != name:
                continue
            if not op.input_params:
                self._history[i] = Operation(
                    name=op.name,
                    params=op.params,
                    n_before=op.n_before,
                    n_after=op.n_after,
                    input_params=dict(input_params),
                )

    def annotate_history(self, index: int, **extra: Any) -> None:
        """Merge *extra* into the recorded output params of history entry *index*.

        Used to attach preset provenance (P3.2) without adding a non-executable
        entry: ``input_params`` stays untouched so replay is unaffected.
        """
        from dataclasses import replace

        entry = self._history[index]
        self._history[index] = replace(entry, params={**entry.params, **extra})

    def copy(self) -> Dataset:
        """Deep-copy: independent DataFrame, row ids, and history."""
        from rdkitai.core.config import get_config
        from rdkitai.engine.molecules import MolCache

        new = Dataset.__new__(Dataset)
        new._df = self._df.copy()
        # Store generations are immutable, so a copy can safely share the handle.
        new._store = self._store
        new._warnings = list(self._warnings)
        new._smiles_col = self._smiles_col
        new._row_ids = list(self._row_ids)
        new._next_row_id = self._next_row_id
        new._mol_cache = MolCache(get_config().mol_cache_size)
        new._history = list(self._history)
        new._provenance = dict(self._provenance)
        new._lineage = {name: entry.copy() for name, entry in self._lineage.items()}
        new._digest_cache = self._digest_cache
        new._lineage_recompute = False
        new._uid = str(uuid.uuid4())
        new._owner_thread = self._owner_thread
        return new

    def working_copy(self) -> Dataset:
        """Return the private copy used by a worker transaction."""
        return self._transaction_clone()

    def adopt(self, working: Dataset) -> Dataset:
        """Adopt a successful working copy in place on the owner thread."""
        self._assert_owner_thread()
        if not isinstance(working, Dataset):
            raise TypeError("working must be a Dataset")
        self._adopt_transaction(working)
        return self

    def set_provenance(self, **kwargs: Any) -> None:
        self._provenance.update(kwargs)

    def _apply_selection(self, mask: list[bool]) -> None:
        """Keep the True positions, as a store selection when out-of-core (P6.3)."""
        self._assert_owner_thread()
        assert self._store is not None
        keep = np.flatnonzero(np.asarray(mask, dtype=bool))
        self._store = self._store.select(self._store._output_indices()[keep])
        self._sync_row_ids()

    def filter_by_mask(self, mask: list[bool], name: str = "filter") -> Dataset:
        n_before = len(self)
        if len(mask) != n_before:
            raise ValueError(f"Mask length {len(mask)} != row count {n_before}")
        if self._store is not None:
            self._apply_selection(mask)
        else:
            self._df = self._df.loc[mask].reset_index(drop=True)
            self._row_ids = [
                r for r, keep in zip(self._row_ids, mask, strict=False) if keep
            ]
        self._clear_mol_cache()
        self._invalidate_fingerprints()
        self._refresh_lineage()
        self._record(name, n_before)
        return self

    def filter_with_report(
        self,
        mask: list[bool],
        name: str,
        reasons: list[str] | None = None,
        max_report_rows: int = 5_000,
        **params: Any,
    ) -> Dataset:
        """Filter rows, recording a per-row removal reason in history.

        Args:
            mask: Keep-flags, one per row.
            name: Operation name.
            reasons: Optional per-row exclusion reason (used for rows removed).
            max_report_rows: Cap on per-row records kept in history (P2.6).
            params: Extra structured context to record in the history entry.
        """
        from rdkitai.engine.transaction import FailureCollector

        n_before = len(self)
        if len(mask) != n_before:
            raise ValueError(f"Mask length {len(mask)} != row count {n_before}")
        removed = [i for i, keep in enumerate(mask) if not keep]
        if reasons is not None and len(reasons) != n_before:
            raise ValueError(f"reasons length {len(reasons)} != row count {n_before}")

        smiles = self.smiles_list()
        failures = FailureCollector(name)
        for i in removed:
            reason = reasons[i] if reasons is not None and reasons[i] else "removed by filter"
            failures.add(self._row_ids[i], smiles[i] if i < len(smiles) else "", "filter", reason)

        detail: dict[str, Any] = {"n_removed": len(removed)}
        if reasons is not None:
            reported = [
                {"row": i, "reason": reasons[i]} for i in removed if reasons[i]
            ]
            detail["removed"] = reported[:max_report_rows]
            if len(reported) > max_report_rows:
                detail["n_report_total"] = len(reported)
        if failures.n_total:
            detail.update(failures.summary())
        detail.update(params)

        if self._store is not None:
            self._apply_selection(mask)
        else:
            self._df = self._df.loc[mask].reset_index(drop=True)
            self._row_ids = [
                r for r, keep in zip(self._row_ids, mask, strict=False) if keep
            ]
        self._clear_mol_cache()
        self._invalidate_fingerprints()
        self._refresh_lineage()
        self._history.append(
            Operation(name=name, params=detail, n_before=n_before, n_after=len(self))
        )
        return self

    def snapshot(self) -> tuple[pd.DataFrame, list[int], tuple[Operation, ...], dict[str, Any]]:
        """Return a deep snapshot for undo/restore.

        Returns:
            ``(df, row_ids, history, provenance)`` — molecules are re-derived
            from SMILES on restore (P2.1), so snapshots stay small.
        """
        provenance = dict(self._provenance)
        provenance[_SMILES_COL_PROVENANCE_KEY] = self._smiles_col
        if self._lineage:
            provenance[_LINEAGE_PROVENANCE_KEY] = {
                name: entry.copy() for name, entry in self._lineage.items()
            }
        # A store generation is immutable, so the snapshot is a cheap handle;
        # an in-memory dataset still snapshots a frame copy.
        first: Any = self._store if self._store is not None else self._df.copy()
        return (
            first,
            list(self._row_ids),
            tuple(self._history),
            provenance,
        )

    @classmethod
    def from_snapshot(cls, state: tuple) -> Dataset:
        """Reconstruct a Dataset from a :meth:`snapshot` tuple."""
        from rdkitai.core.config import get_config
        from rdkitai.engine.molecules import MolCache

        first, row_ids, history, provenance = state
        provenance = dict(provenance)
        lineage = provenance.pop(_LINEAGE_PROVENANCE_KEY, {})
        smiles_col = provenance.pop(_SMILES_COL_PROVENANCE_KEY, "SMILES")
        new = cls.__new__(cls)
        if isinstance(first, ChunkStore):
            new._df = pd.DataFrame()
            new._store = first
        else:
            new._df = first.copy()
            new._store = None
        new._warnings = []
        new._smiles_col = smiles_col
        new._row_ids = list(row_ids)
        new._next_row_id = (max(row_ids) + 1) if row_ids else 0
        new._mol_cache = MolCache(get_config().mol_cache_size)
        new._history = list(history)
        new._provenance = provenance
        new._lineage = {name: entry.copy() for name, entry in lineage.items()}
        new._digest_cache = None
        new._lineage_recompute = False
        new._uid = str(uuid.uuid4())
        return new

    def __setstate_from_snapshot__(self, state: tuple) -> None:
        """Restore this Dataset in place from a :meth:`snapshot` tuple."""
        first, row_ids, history, provenance = state
        provenance = dict(provenance)
        lineage = provenance.pop(_LINEAGE_PROVENANCE_KEY, {})
        smiles_col = provenance.pop(_SMILES_COL_PROVENANCE_KEY, "SMILES")
        if isinstance(first, ChunkStore):
            self._df = pd.DataFrame()
            self._store = first
        else:
            self._df = first.copy()
            self._store = None
        self._smiles_col = smiles_col
        self._row_ids = list(row_ids)
        self._next_row_id = (max(row_ids) + 1) if row_ids else 0
        self._history = list(history)
        self._provenance = provenance
        self._lineage = {name: entry.copy() for name, entry in lineage.items()}
        self._digest_cache = None
        self._lineage_recompute = False
        self._clear_mol_cache()
        self._invalidate_fingerprints()

    def add_column(
        self,
        col_name: str,
        values: list,
        record: bool = True,
        name: str = "add_column",
        *,
        derived_op: str | None = None,
        derived_params: dict[str, Any] | None = None,
    ) -> Dataset:
        """Add a column; pass *derived_op* to record its lineage (P2.7)."""
        self._assert_owner_thread()
        n_before = len(self)
        if len(values) != n_before:
            raise ValueError(f"Column length {len(values)} != row count {n_before}")
        if self._store is not None:
            self._store = self._store.add_column(col_name, list(values))
        else:
            self._df[col_name] = values
        if col_name == self._smiles_col:
            self._digest_cache = None
        if derived_op:
            self._record_lineage(col_name, derived_op, derived_params)
        else:
            # A user-supplied column replaces any derived column of the same name.
            self._lineage.pop(col_name, None)
        if record:
            self._record(name, n_before, column=col_name)
        return self

    def transform_molecules(
        self,
        func: Callable[[Any], tuple[str, Any] | None],
        name: str,
        smiles_col: str = "SMILES",
        **params: Any,
    ) -> Dataset:
        """Apply *func* to every Mol, replacing SMILES + Mol pairs.

        ``func`` receives a Mol and returns ``(new_smiles, new_mol)`` on
        success, or ``None`` to leave that row untouched (recorded as a
        failure). ``n_input == n_output`` is preserved; nothing is dropped.
        """
        self._assert_owner_thread()
        from rdkitai.engine.transaction import FailureCollector

        n_before = len(self)
        n_failed = 0
        new_smiles: list[str] = []
        failures = FailureCollector(name)
        for i, original, mol in self._iter_rows_with_mol(smiles_col):
            try:
                result = func(mol)
            except Exception:
                result = None
            if result is None:
                n_failed += 1
                stage = "parse" if mol is None else "transform"
                failures.add(
                    self._row_ids[i],
                    original,
                    stage,
                    "unparseable SMILES" if stage == "parse" else f"{name} failed",
                )
                new_smiles.append(original)
            else:
                new_smiles.append(result[0])
        self.add_column(smiles_col, new_smiles, record=False)
        self._clear_mol_cache()
        self._invalidate_fingerprints()
        summary: dict[str, Any] = {"n_failed": n_failed, **params}
        if failures.n_total:
            summary.update(failures.summary())
        self._history.append(
            Operation(
                name=name,
                params=summary,
                n_before=n_before,
                n_after=len(self),
            )
        )
        self._on_molecules_transformed(f"{name} changed structures")
        return self

    def _iter_rows_with_mol(
        self, smiles_col: str = "SMILES"
    ) -> Iterator[tuple[int, Any, Any]]:
        """Yield ``(row, original_smiles, mol)`` with bounded parsing (both modes)."""
        from rdkitai.core.config import get_config

        if self._store is not None:
            base = 0
            size = get_config().chunk_size
            for chunk in self._store.iter_chunks([smiles_col], chunk_size=size):
                for offset, smile in enumerate(chunk[smiles_col].tolist()):
                    index = base + offset
                    yield index, smile, self._mol_cache.get(index, smile)
                base += len(chunk)
            return
        column = self._df[smiles_col]
        for index in range(len(column)):
            smile = column.iloc[index]
            yield index, smile, self._mol_cache.get(index, smile)

    def transform_with_report(
        self,
        func: Callable[[Any], tuple[str | None, Any, dict[str, Any]]],
        name: str,
        smiles_col: str = "SMILES",
        flag_col: str = "_rdkitai_flag",
        removed_col: str = "_rdkitai_removed_fragments",
        max_report_rows: int = 5000,
        summarize: Callable[[list[dict[str, Any]], int], dict[str, Any]] | None = None,
        **params: Any,
    ) -> Dataset:
        """Apply *func* per Mol, recording per-row flags and removed fragments.

        ``func`` receives a Mol and returns ``(new_smiles, new_mol, report)``
        where ``report`` may carry ``flag`` and ``removed`` keys. A
        ``new_smiles`` of ``None`` keeps the original row (recorded as a
        failure); ``flag`` still applies.

        Per-row reports are capped at ``max_report_rows`` in the history entry
        (defect 22); full counts are preserved by the ``summarize`` callback.
        """
        self._assert_owner_thread()
        from rdkitai.engine.transaction import FailureCollector

        n_before = len(self)
        n_failed = 0
        new_smiles: list[str] = []
        flags: list[str] = []
        removed: list[str] = []
        reports: list[dict[str, Any]] = []
        failures = FailureCollector(name)

        for i, original, mol in self._iter_rows_with_mol(smiles_col):
            try:
                smi, _new_mol, report = func(mol)
            except Exception:
                smi, report = None, {"flag": "unparseable", "removed": []}
            report = dict(report or {})
            if smi is None:
                n_failed += 1
                stage = "parse" if mol is None else "standardize"
                reason = (
                    "unparseable SMILES"
                    if stage == "parse"
                    else (report.get("flag") or f"{name} failed")
                )
                failures.add(self._row_ids[i], original, stage, reason)
                new_smiles.append(original)
                flags.append(report.get("flag", "unparseable"))
                removed.append("")
                reports.append({"row": i, **report})
            else:
                new_smiles.append(smi)
                flags.append(report.get("flag", ""))
                removed.append(";".join(report.get("removed", [])))
                reports.append({"row": i, **report})

        self.add_column(smiles_col, new_smiles, record=False)
        self.add_column(flag_col, flags, record=False)
        self.add_column(removed_col, removed, record=False)
        self._clear_mol_cache()
        self._invalidate_fingerprints()

        summary: dict[str, Any] = summarize(reports, n_failed) if summarize else {}
        summary["n_failed"] = n_failed
        summary.update(params)
        summary["removed"] = reports[:max_report_rows]
        if len(reports) > max_report_rows:
            summary["n_report_total"] = len(reports)
        if failures.n_total:
            summary.update(failures.summary())
        self._history.append(
            Operation(
                name=name,
                params=summary,
                n_before=n_before,
                n_after=len(self),
            )
        )
        self._on_molecules_transformed(f"{name} changed structures")
        return self

    def compute_column(
        self,
        col_name: str,
        func: Callable[[Any], Any],
        source_col: str | None = None,
        *,
        derived_op: str | None = None,
        derived_params: dict[str, Any] | None = None,
    ) -> Dataset:
        self._assert_owner_thread()
        n_before = len(self)
        if source_col and source_col in self.columns:
            self.add_column(
                col_name,
                [func(value) for value in self.column(source_col).tolist()],
                record=False,
            )
        else:
            values = []
            for _index, _smile, mol in self._iter_rows_with_mol(self._smiles_col):
                values.append(func(mol))
            self.add_column(col_name, values, record=False)
        if derived_op:
            self._record_lineage(col_name, derived_op, derived_params)
        self._record("compute_column", n_before, column=col_name)
        return self

    def sort(
        self,
        columns: str | list[str],
        name: str = "sort",
        ascending: bool = True,
    ) -> Dataset:
        """Sort rows by one or more columns, reordering mols in lockstep."""
        self._assert_owner_thread()
        n_before = len(self)
        if isinstance(columns, str):
            columns = [columns]
        if self._store is not None:
            for column in reversed(columns):
                self._store = self._store.sorted_selection(column, ascending=ascending)
            self._sync_row_ids()
        else:
            # Stable sort: ties keep their previous order, so a sort is
            # deterministic and matches the out-of-core path exactly (I13).
            order = self._df.sort_values(
                by=columns, ascending=ascending, kind="mergesort"
            ).index
            self._df = self._df.iloc[order].reset_index(drop=True)
            self._row_ids = [self._row_ids[i] for i in order]
        self._clear_mol_cache()
        self._invalidate_fingerprints()
        self._refresh_lineage()
        self._record(name, n_before, columns=columns, ascending=ascending)
        return self

    def drop_columns(self, columns: Iterable[str], name: str = "drop_columns") -> Dataset:
        """Drop columns in either mode, keeping lineage consistent."""
        self._assert_owner_thread()
        names = [str(column) for column in columns]
        n_before = len(self)
        present = [column for column in names if column in self.columns]
        if self._store is not None:
            self._store = self._store.drop_columns(present)
        else:
            self._df = self._df.drop(columns=present)
        for column in present:
            self.drop_lineage(column)
        self._record(name, n_before, columns=names)
        return self

    def rename_column(self, old: str, new: str, name: str = "rename_column") -> Dataset:
        """Rename a column in either mode, following the lineage entry."""
        self._assert_owner_thread()
        if old not in self.columns:
            raise ValueError(f"Column {old!r} not in dataset columns {self.columns}")
        self._assert_owner_thread()
        n_before = len(self)
        if self._store is not None:
            self._store = self._store.rename_column(old, new)
        else:
            self._df = self._df.rename(columns={old: new})
        if old == self._smiles_col:
            self._smiles_col = new
            self._digest_cache = None
        self.rename_lineage(old, new)
        self._record(name, n_before, old=old, new=new)
        return self

    def merge(self, other: Dataset, name: str = "merge") -> Dataset:
        """Concatenate *other* below this dataset (rows and mols).

        Out-of-core datasets are materialised first: a merge needs both row
        sets at once, so streaming it would not save memory (P6.1 scope).
        """
        n_before = len(self)
        self._df = pd.concat([self.df, other.df], ignore_index=True)
        self._store = None
        added = len(other)
        self._row_ids = list(self._row_ids) + list(
            range(self._next_row_id, self._next_row_id + added)
        )
        self._next_row_id += added
        self._clear_mol_cache()
        self._invalidate_fingerprints()
        # New rows have no values for existing derived columns: make it visible.
        self._digest_cache = None
        self._mark_lineage_stale("rows merged")
        self._record(name, n_before, added=len(other))
        return self

    # ------------------------------------------------------------------
    # Transaction support (P2.6)
    # ------------------------------------------------------------------
    def _transaction_clone(self) -> Dataset:
        """A full working copy that shares the fingerprint-sidecar identity."""
        from rdkitai.core.config import get_config
        from rdkitai.engine.molecules import MolCache

        clone = Dataset.__new__(Dataset)
        clone._df = self._df.copy()
        # Generations are immutable, so a clone can share the store handle.
        clone._store = self._store
        clone._warnings = list(self._warnings)
        clone._smiles_col = self._smiles_col
        clone._row_ids = list(self._row_ids)
        clone._next_row_id = self._next_row_id
        clone._mol_cache = MolCache(get_config().mol_cache_size)
        clone._history = list(self._history)
        clone._provenance = dict(self._provenance)
        clone._lineage = {
            name: entry.copy() for name, entry in self._lineage.items()
        }
        clone._digest_cache = self._digest_cache
        clone._lineage_recompute = False
        # Sharing the uid keeps already-cached fingerprints usable during the
        # transaction; a rollback simply discards the clone.
        clone._uid = self._uid
        # A working copy belongs to its worker; the live dataset remains
        # guarded and is only adopted by its owner thread.
        clone._owner_thread = None
        return clone

    def _adopt_transaction(self, working: Dataset) -> None:
        """Commit a successful transaction clone in place."""
        self._assert_owner_thread()
        self._df = working._df
        self._store = working._store
        self._warnings = list(working._warnings)
        self._smiles_col = working._smiles_col
        self._row_ids = list(working._row_ids)
        self._next_row_id = working._next_row_id
        self._mol_cache = working._mol_cache
        self._history = list(working._history)
        self._provenance = dict(working._provenance)
        self._lineage = {
            name: entry.copy() for name, entry in working._lineage.items()
        }
        self._digest_cache = working._digest_cache
        self._lineage_recompute = False
        # The uid is intentionally unchanged: sidecar entries were written
        # under it and the row ids still describe this dataset.

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _mol_from_smiles(smiles: str):
        """Parse a single SMILES; return None on failure (compat shim)."""
        from rdkitai.engine.molecules import mol_from_smiles

        return mol_from_smiles(smiles)
