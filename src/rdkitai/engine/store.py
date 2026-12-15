"""Out-of-core chunked columnar store (P6.1).

A large library does not need every column resident at once. This store keeps
the rows in Parquet chunks under a dataset root and exposes the operations the
engine actually needs — row selection, one-column reads, chunked iteration,
chunked column writes and streaming export — so memory tracks the *chunk*, not
the library.

Layout (append-only generations; a mutation writes a new manifest that reuses
existing column files):

    <root>/
      gen-0001/manifest.json          columns: name -> relative path + dtype
      gen-0001/row_ids.npy
      gen-0001/selection.npy          optional: int64 row indices (output order)
      gen-0001/col-<slug>-<hash>/chunk-00000.parquet

Design rules
------------
- **Immutable generations.** ``select``, ``add_column`` and friends return a
  *new* :class:`ChunkStore`; nothing is mutated, so an undo snapshot is a cheap
  reference to the previous generation.
- **Column projection.** Reading one column never reads the others; a sort reads
  only its key column.
- **Selections, not copies.** A filter stores an int64 index array (8 bytes per
  kept row), never a duplicated frame.
- Fingerprints and depictions never enter the store (D7); it holds frame
  columns only.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FORMAT = "rdkitai-chunkstore"
VERSION = 1
#: Default rows per chunk when a caller does not choose one.
DEFAULT_CHUNK_ROWS = 50_000
#: Rows per output chunk when iterating a selection.
DEFAULT_OUTPUT_CHUNK = 50_000

_MANIFEST = "manifest.json"
_ROW_IDS = "row_ids.npy"
_SELECTION = "selection.npy"


class StoreError(RuntimeError):
    """Raised when a store cannot be read or is internally inconsistent."""


def _slug(name: str) -> str:
    digest = hashlib.sha1(str(name).encode("utf-8")).hexdigest()[:8]
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))[:40]
    return f"{safe}-{digest}"


def _series_dtype(series: pd.Series) -> str:
    dtype = series.dtype
    if str(dtype) in ("string", "str"):
        return "string"
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(dtype):
        return "Int64"
    if pd.api.types.is_float_dtype(dtype):
        return "Float64"
    return "object"


def _infer_values_dtype(values: list) -> str:
    """Infer a stable storage dtype for a Python list of column values.

    ``pd.Series([1.0, pd.NA])`` infers ``object``, which would lose the
    nullable numeric type and make a store read return ``nan`` where memory
    returns ``<NA>``. ``pd.array`` infers the extension dtype correctly.
    """
    try:
        array = pd.array(values)
    except (TypeError, ValueError):  # pragma: no cover - exotic values
        return "object"
    dtype = array.dtype
    if isinstance(dtype, pd.StringDtype) or str(dtype) in ("string", "str"):
        return "string"
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(dtype):
        return "Int64"
    if pd.api.types.is_float_dtype(dtype):
        return "Float64"
    return "object"


def _cast(series: pd.Series, dtype: str) -> pd.Series:
    if dtype == "object":
        return series
    try:
        return series.astype(dtype)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return series


@dataclass(frozen=True)
class StoreInfo:
    """Cheap, read-only description of a store generation."""

    root: str
    generation: int
    total_rows: int
    rows: int
    n_chunks: int
    columns: tuple[str, ...]
    disk_bytes: int


class ChunkStore:
    """Append-only chunked Parquet store with row-id selections."""

    __slots__ = (
        "_root",
        "_generation",
        "_manifest",
        "_selection",
        "_owner",
        "_row_cache",
        "_ids_cache",
    )

    def __init__(
        self,
        root: Path,
        generation: int,
        manifest: dict[str, Any],
        selection: np.ndarray | None = None,
        owner: tempfile.TemporaryDirectory | None = None,
    ) -> None:
        self._root = Path(root)
        self._generation = int(generation)
        self._manifest = manifest
        self._selection = selection
        self._owner = owner
        self._row_cache: tuple[int, pd.DataFrame] | None = None
        self._ids_cache: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_chunks(
        cls,
        chunks: Iterable[pd.DataFrame],
        *,
        root: Path | str | None = None,
        row_ids: Iterable[int] | None = None,
        chunk_rows: int = DEFAULT_CHUNK_ROWS,
    ) -> ChunkStore:
        """Write *chunks* into a fresh store (one store chunk per input frame)."""
        if root is None:
            owner = tempfile.TemporaryDirectory(prefix="rdkitai-store-")
            root_path = Path(owner.name)
        else:
            owner = None
            root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True)

        gen_dir = root_path / "gen-0001"
        gen_dir.mkdir()
        columns: dict[str, dict[str, Any]] = {}
        sizes: list[int] = []

        for _chunk, frame in enumerate(chunks):
            if frame is None or len(frame) == 0:
                continue
            frame = frame.reset_index(drop=True)
            sizes.append(len(frame))
            for name in frame.columns:
                if name not in columns:
                    columns[str(name)] = {
                        "path": f"gen-0001/col-{_slug(name)}",
                        "dtype": _series_dtype(frame[name]),
                    }
                _write_series(
                    frame[name],
                    root_path / columns[str(name)]["path"],
                    len(sizes) - 1,
                )

        total = int(sum(sizes))
        explicit = row_ids is not None
        if explicit:
            ids = np.asarray(list(row_ids), dtype=np.int64)
            if ids.size != total:
                raise ValueError(f"row_ids length {ids.size} != {total} rows")
            np.save(gen_dir / _ROW_IDS, ids)

        manifest = {
            "format": FORMAT,
            "version": VERSION,
            "generation": 1,
            "chunk_rows": sizes,
            "columns": columns,
            "explicit_row_ids": explicit,
        }
        (gen_dir / _MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return cls(root_path, 1, manifest, None, owner)

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        root: Path | str | None = None,
        row_ids: Iterable[int] | None = None,
        chunk_rows: int = DEFAULT_CHUNK_ROWS,
    ) -> ChunkStore:
        """Write a frame as chunks of at most *chunk_rows* rows."""
        size = max(1, int(chunk_rows))

        def _chunks() -> Iterator[pd.DataFrame]:
            for start in range(0, len(frame), size):
                yield frame.iloc[start : start + size]

        return cls.from_chunks(_chunks(), root=root, row_ids=row_ids, chunk_rows=size)

    @classmethod
    def open(cls, root: Path | str, generation: int | None = None) -> ChunkStore:
        """Re-open an existing store, optionally an older generation."""
        root_path = Path(root)
        if generation is None:
            gens = sorted(
                int(p.name.split("-")[1])
                for p in root_path.glob("gen-*")
                if p.is_dir() and (p / _MANIFEST).exists()
            )
            if not gens:
                raise StoreError(f"no store generations under {root_path}")
            generation = gens[-1]
        gen_dir = root_path / f"gen-{generation:04d}"
        manifest = json.loads((gen_dir / _MANIFEST).read_text(encoding="utf-8"))
        if manifest.get("format") != FORMAT:
            raise StoreError(f"{gen_dir} is not an MolForge store manifest")
        selection_file = gen_dir / _SELECTION
        selection = np.load(selection_file) if selection_file.exists() else None
        return cls(root_path, generation, manifest, selection)

    # ------------------------------------------------------------------
    # Description
    # ------------------------------------------------------------------
    @property
    def root(self) -> Path:
        return self._root

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def total_rows(self) -> int:
        return int(sum(self._manifest.get("chunk_rows", [])))

    def _has_explicit_row_ids(self) -> bool:
        """True when row ids were supplied by the caller and stored on disk."""
        flag = self._manifest.get("explicit_row_ids")
        if flag is None:  # stores written before the flag existed
            return (self._root / f"gen-{self._generation:04d}" / _ROW_IDS).exists()
        return bool(flag)

    @property
    def row_ids(self) -> np.ndarray:
        if not self._has_explicit_row_ids():
            # Implicit ids are 0..total_rows-1; never written, so appends are O(chunk).
            return np.arange(self.total_rows, dtype=np.int64)
        if self._ids_cache is None:
            self._ids_cache = np.load(self._root / f"gen-{self._generation:04d}" / _ROW_IDS)
        return self._ids_cache

    def _output_indices(self) -> np.ndarray:
        if self._selection is None:
            return np.arange(self.total_rows, dtype=np.int64)
        return self._selection

    @property
    def n_rows(self) -> int:
        return int(self._output_indices().size)

    @property
    def columns(self) -> list[str]:
        return list(self._manifest.get("columns", {}))

    @property
    def dtypes(self) -> dict[str, str]:
        return {
            name: str(spec.get("dtype", "object"))
            for name, spec in self._manifest.get("columns", {}).items()
        }

    @property
    def chunk_rows(self) -> list[int]:
        return list(self._manifest.get("chunk_rows", []))

    def _offsets(self) -> np.ndarray:
        return np.concatenate(([0], np.cumsum(self.chunk_rows))).astype(np.int64)

    def memory_bytes(self) -> int:
        """Resident bytes this handle adds (selection + row ids), not on-disk."""
        size = 0 if self._selection is None else int(self._selection.nbytes)
        return size + 8 * len(self.row_ids)

    def disk_bytes(self) -> int:
        return sum(p.stat().st_size for p in self._root.rglob("*.parquet"))

    def info(self) -> StoreInfo:
        return StoreInfo(
            root=str(self._root),
            generation=self._generation,
            total_rows=self.total_rows,
            rows=self.n_rows,
            n_chunks=len(self.chunk_rows),
            columns=tuple(self.columns),
            disk_bytes=self.disk_bytes(),
        )

    def __len__(self) -> int:
        return self.n_rows

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ChunkStore(gen={self._generation}, rows={self.n_rows}/{self.total_rows}, "
            f"chunks={len(self.chunk_rows)}, cols={len(self.columns)})"
        )

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------
    def _column_dir(self, name: str) -> Path:
        try:
            spec = self._manifest["columns"][name]
        except KeyError as exc:
            raise StoreError(
                f"column {name!r} is not in the store (have {self.columns})"
            ) from exc
        return self._root / spec["path"]

    def _read_chunk(self, name: str, chunk: int) -> pd.Series:
        path = self._column_dir(name) / f"chunk-{chunk:05d}.parquet"
        series = pd.read_parquet(path).iloc[:, 0]
        series.name = name
        return _cast(series.reset_index(drop=True), self.dtypes.get(name, "object"))

    def iter_chunks(
        self,
        columns: Iterable[str] | None = None,
        *,
        chunk_size: int = DEFAULT_OUTPUT_CHUNK,
    ) -> Iterator[pd.DataFrame]:
        """Yield the selected rows in output order, one bounded chunk at a time."""
        names = list(columns) if columns is not None else self.columns
        missing = [name for name in names if name not in self._manifest["columns"]]
        if missing:
            raise StoreError(f"unknown columns {missing}; store has {self.columns}")
        sel = self._output_indices()
        if sel.size == 0:
            return
        size = max(1, int(chunk_size))
        offsets = self._offsets()
        monotonic = bool(np.all(np.diff(sel) > 0))
        for start in range(0, sel.size, size):
            out_index = sel[start : start + size]
            if monotonic:
                yield self._gather_contiguous(out_index, names, offsets)
            else:
                yield self._gather_scattered(out_index, names, offsets)

    def _gather_contiguous(
        self, out_index: np.ndarray, names: list[str], offsets: np.ndarray
    ) -> pd.DataFrame:
        first = int(np.searchsorted(offsets, out_index[0], side="right") - 1)
        last = int(np.searchsorted(offsets, out_index[-1], side="right") - 1)
        parts: list[pd.DataFrame] = []
        for chunk in range(first, last + 1):
            lo, hi = int(offsets[chunk]), int(offsets[chunk + 1])
            intersect = out_index[(out_index >= lo) & (out_index < hi)]
            if intersect.size == 0:
                continue
            local = intersect - lo
            parts.append(
                pd.DataFrame(
                    {name: self._read_chunk(name, chunk).to_numpy()[local] for name in names}
                )
            )
        if not parts:
            return pd.DataFrame({name: pd.Series(dtype="object") for name in names})
        frame = pd.concat(parts, ignore_index=True)
        return _cast_frame(frame, self.dtypes)

    def _gather_scattered(
        self, out_index: np.ndarray, names: list[str], offsets: np.ndarray
    ) -> pd.DataFrame:
        chunk_of = np.searchsorted(offsets, out_index, side="right") - 1
        order = np.argsort(chunk_of, kind="stable")
        sorted_chunks = chunk_of[order]
        sorted_rows = out_index[order]
        parts: list[pd.DataFrame] = []
        positions: list[np.ndarray] = []
        start = 0
        while start < sorted_chunks.size:
            stop = start
            chunk = int(sorted_chunks[start])
            while stop < sorted_chunks.size and sorted_chunks[stop] == chunk:
                stop += 1
            local = sorted_rows[start:stop] - offsets[chunk]
            frame = pd.DataFrame(
                {name: self._read_chunk(name, chunk).to_numpy()[local] for name in names}
            )
            parts.append(frame)
            positions.append(order[start:stop])
            start = stop
        merged = pd.concat(parts, ignore_index=True)
        merged["__position__"] = np.concatenate(positions)
        merged = merged.sort_values("__position__", kind="stable")
        merged = merged.drop(columns=["__position__"]).reset_index(drop=True)
        return _cast_frame(merged, self.dtypes)

    def column(self, name: str) -> pd.Series:
        """Read one column in output order (column projection, never the frame)."""
        chunks = [self._read_chunk(name, i) for i in range(len(self.chunk_rows))]
        full = (
            pd.concat(chunks, ignore_index=True)
            if chunks
            else pd.Series(dtype=self.dtypes.get(name, "object"))
        )
        sel = self._output_indices()
        if sel.size == full.size and np.array_equal(sel, np.arange(full.size)):
            return full
        return full.take(sel).reset_index(drop=True)

    def _cached_chunk(self, chunk: int) -> pd.DataFrame:
        cache = self._row_cache
        if cache is not None and cache[0] == chunk:
            return cache[1]
        frame = pd.DataFrame(
            {name: self._read_chunk(name, chunk) for name in self.columns}
        )
        self._row_cache = (chunk, frame)
        return frame

    def row(self, index: int) -> dict[str, Any]:
        """One full row by output position (grid, dock, SDF streaming)."""
        sel = self._output_indices()
        if index < 0 or index >= sel.size:
            raise IndexError(index)
        global_index = int(sel[index])
        offsets = self._offsets()
        chunk = int(np.searchsorted(offsets, global_index, side="right") - 1)
        local = global_index - int(offsets[chunk])
        values = self._cached_chunk(chunk).iloc[local]
        return {name: values[name] for name in self.columns}

    def value_at(self, name: str, index: int) -> Any:
        """One column value by output position (shares the one-chunk cache)."""
        sel = self._output_indices()
        if index < 0 or index >= sel.size:
            raise IndexError(index)
        global_index = int(sel[index])
        offsets = self._offsets()
        chunk = int(np.searchsorted(offsets, global_index, side="right") - 1)
        local = global_index - int(offsets[chunk])
        return self._cached_chunk(chunk).iloc[local][name]

    def materialise(self) -> pd.DataFrame:
        """Load every selected row into memory (explicit opt-in)."""
        parts = list(self.iter_chunks())
        if not parts:
            return pd.DataFrame(columns=self.columns)
        return _cast_frame(pd.concat(parts, ignore_index=True), self.dtypes)

    # ------------------------------------------------------------------
    # New generations
    # ------------------------------------------------------------------
    def _new_generation(
        self,
        *,
        selection: np.ndarray | None,
        mutate: Callable[[Path, dict[str, Any]], None] | None = None,
    ) -> ChunkStore:
        generation = self._generation + 1
        gen_dir = self._root / f"gen-{generation:04d}"
        while gen_dir.exists():
            generation += 1
            gen_dir = self._root / f"gen-{generation:04d}"
        gen_dir.mkdir(parents=True)
        manifest = json.loads(json.dumps(self._manifest))
        manifest["generation"] = generation
        if mutate is not None:
            mutate(gen_dir, manifest)
        (gen_dir / _MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if self._has_explicit_row_ids():
            shutil.copyfile(
                self._root / f"gen-{self._generation:04d}" / _ROW_IDS, gen_dir / _ROW_IDS
            )
        if selection is not None:
            np.save(gen_dir / _SELECTION, np.asarray(selection, dtype=np.int64))
        return ChunkStore(self._root, generation, manifest, selection, self._owner)

    def select(self, indices: Iterable[int]) -> ChunkStore:
        """Return a new generation viewing only *indices* (output order kept)."""
        array = np.asarray(list(indices), dtype=np.int64)
        if array.size and (array.min() < 0 or array.max() >= self.total_rows):
            raise IndexError(f"selection outside [0, {self.total_rows})")
        identity = array.size == self.total_rows and np.array_equal(
            array, np.arange(self.total_rows)
        )
        return self._new_generation(selection=None if identity else array)

    def add_column(
        self, name: str, values: Iterable[Any], *, dtype: str | None = None
    ) -> ChunkStore:
        """Append a column whose values align with the **selected** rows."""
        values_list = list(values)
        if len(values_list) != self.n_rows:
            raise ValueError(
                f"column {name!r} has {len(values_list)} values, expected {self.n_rows}"
            )
        resolved = dtype or _infer_values_dtype(values_list)
        series = pd.Series(values_list)
        series = _cast(series, resolved)

        total = self.total_rows
        full = pd.Series(pd.NA, index=pd.RangeIndex(total), dtype="object")
        if total:
            sel = self._output_indices()
            full.iloc[sel] = list(series.to_numpy())
            full = _cast(full, resolved)

        offsets = self._offsets()

        def mutate(gen_dir: Path, manifest: dict[str, Any]) -> None:
            directory = f"{gen_dir.name}/col-{_slug(name)}"
            for chunk in range(len(self.chunk_rows)):
                start, end = int(offsets[chunk]), int(offsets[chunk + 1])
                _write_series(full.iloc[start:end], self._root / directory, chunk)
            manifest["columns"][name] = {"path": directory, "dtype": resolved}

        return self._new_generation(selection=self._selection, mutate=mutate)

    def append_rows(self, frame: pd.DataFrame) -> ChunkStore:
        """Append rows as a new chunk (streaming ingest)."""
        frame = frame.reset_index(drop=True)
        if len(frame) == 0:
            return self
        if not self._manifest.get("columns"):
            raise StoreError("cannot append rows to a store with no columns")
        if self._selection is not None:
            raise StoreError(
                "cannot append rows to a filtered store: the new rows would not be "
                "visible in the current selection"
            )

        def mutate(gen_dir: Path, manifest: dict[str, Any]) -> None:
            chunk = len(self.chunk_rows)
            for name in manifest["columns"]:
                if name not in frame.columns:
                    raise ValueError(f"appended frame is missing column {name!r}")
                _write_series(
                    frame[name],
                    self._root / manifest["columns"][name]["path"],
                    chunk,
                )
            manifest["chunk_rows"] = list(manifest["chunk_rows"]) + [len(frame)]

        new_store = self._new_generation(selection=self._selection, mutate=mutate)
        if self._has_explicit_row_ids():
            ids = np.concatenate(
                [self.row_ids, np.arange(self.total_rows, self.total_rows + len(frame))]
            )
            np.save(new_store.root / f"gen-{new_store.generation:04d}" / _ROW_IDS, ids)
        return new_store

    def drop_columns(self, names: Iterable[str]) -> ChunkStore:
        dropped = list(names)

        def mutate(_gen_dir: Path, manifest: dict[str, Any]) -> None:
            for name in dropped:
                manifest["columns"].pop(name, None)

        return self._new_generation(selection=self._selection, mutate=mutate)

    def rename_column(self, old: str, new: str) -> ChunkStore:
        if old not in self._manifest["columns"]:
            raise StoreError(f"unknown column {old!r}")

        def mutate(_gen_dir: Path, manifest: dict[str, Any]) -> None:
            manifest["columns"][new] = manifest["columns"].pop(old)

        return self._new_generation(selection=self._selection, mutate=mutate)

    def sorted_selection(self, name: str, ascending: bool = True) -> ChunkStore:
        """Order rows by one column (column projection; stable, NaN last)."""
        values = self.column(name)
        frame = pd.DataFrame(
            {"__order__": values.to_numpy(), "__index__": self._output_indices()}
        )
        try:
            ordered = frame.sort_values(
                "__order__", ascending=ascending, kind="mergesort", na_position="last"
            )
        except TypeError:
            ordered = frame.assign(
                __order__=frame["__order__"].astype(str)
            ).sort_values("__order__", ascending=ascending, kind="mergesort")
        return self.select(ordered["__index__"].to_numpy())

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def cleanup(self) -> None:
        """Delete the store root (only for stores this process owns)."""
        if self._owner is not None:
            self._owner.cleanup()


class FrameSink:
    """Accumulate frames, spilling to a store once a row budget is crossed.

    Used by the streaming readers (P6.2): below *row_limit* the frames stay in
    memory (fast path); above it every batch is written as a chunk, so the file
    is never resident twice and the peak is bounded by one batch.
    """

    def __init__(
        self,
        *,
        row_limit: int,
        chunk_rows: int = DEFAULT_CHUNK_ROWS,
        root: Path | str | None = None,
    ) -> None:
        self._limit = max(0, int(row_limit))
        self._chunk_rows = max(1, int(chunk_rows))
        self._root = root
        self._frames: list[pd.DataFrame] = []
        self._rows = 0
        self._store: ChunkStore | None = None
        self._pending: list[pd.DataFrame] = []
        self._pending_rows = 0

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def spilled(self) -> bool:
        return self._store is not None

    def add(self, frame: pd.DataFrame) -> None:
        if frame is None or len(frame) == 0:
            return
        self._rows += len(frame)
        if self._store is None and self._rows > self._limit:
            # The first batch can already be over the limit (a large chunk or a
            # zero limit): seed the store with it instead of an empty manifest,
            # which could never be appended to.
            seed = [frame] if not self._frames else self._frames
            self._store = ChunkStore.from_chunks(
                seed, root=self._root, chunk_rows=self._chunk_rows
            )
            self._frames = []
            if seed[0] is frame:
                return
        if self._store is None:
            self._frames.append(frame)
            return
        self._pending.append(frame)
        self._pending_rows += len(frame)
        if self._pending_rows >= self._chunk_rows:
            self._flush()

    def _flush(self) -> None:
        if self._store is None or not self._pending:
            return
        combined = pd.concat(self._pending, ignore_index=True)
        self._store = self._store.append_rows(combined)
        self._pending = []
        self._pending_rows = 0

    def finish(self) -> tuple[pd.DataFrame | None, ChunkStore | None]:
        if self._store is None:
            frame = (
                pd.concat(self._frames, ignore_index=True)
                if self._frames
                else pd.DataFrame()
            )
            return frame, None
        self._flush()
        return None, self._store


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _cast_frame(frame: pd.DataFrame, dtypes: dict[str, str]) -> pd.DataFrame:
    for name, dtype in dtypes.items():
        if name in frame.columns and dtype != "object":
            frame[name] = _cast(frame[name], dtype)
    return frame


def _write_series(series: pd.Series, directory: Path, chunk: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"chunk-{chunk:05d}.parquet"
    series.reset_index(drop=True).to_frame(name="value").to_parquet(target, index=False)


def new_root(prefix: str = "rdkitai-store-") -> tuple[Path, tempfile.TemporaryDirectory]:
    """Create an owned temporary store root."""
    owner = tempfile.TemporaryDirectory(prefix=prefix)
    return Path(owner.name), owner
