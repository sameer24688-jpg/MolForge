"""Molecular file I/O: .smi, .txt (SMILES), .mol, .sdf.

Every failed record is recorded with its line number and reason.
Records are **never dropped silently**.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from rdkitai.engine.dataset import Dataset

logger = logging.getLogger(__name__)


@dataclass
class ParseFailure:
    """Captures one parse failure with precise location."""

    line: int
    reason: str
    raw: str = ""


@dataclass
class ReadResult:
    """Result of a molecular file read operation."""

    dataset: Dataset
    failures: list[ParseFailure] = field(default_factory=list)
    n_attempted: int = 0
    #: Exact failure count even when the per-row list is capped (P6.2).
    n_failed_total: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def n_loaded(self) -> int:
        return len(self.dataset)

    @property
    def n_failed(self) -> int:
        return self.n_failed_total or len(self.failures)


class RowLimitExceededError(RuntimeError):
    """Raised when a file holds more rows than ``config.max_rows`` (P6.4)."""


#: Default rows per streaming batch.
STREAM_CHUNK_ROWS = 50_000
#: Per-row parse failures kept for the caller; the count is always exact.
MAX_RECORDED_FAILURES = 5_000


def _loader_config(out_of_core: bool | None, chunk_rows: int | None):
    from rdkitai.core.config import get_config

    cfg = get_config()
    if out_of_core is None:
        limit = int(cfg.in_memory_row_limit)
    elif out_of_core:
        limit = 0
    else:
        limit = int(cfg.max_rows) + 1
    return cfg, limit, int(chunk_rows or cfg.store_chunk_rows or STREAM_CHUNK_ROWS)


def _finish_streaming(
    sink,
    *,
    smiles_col: str,
    source: str,
    fmt: str,
    failures: list[ParseFailure],
    n_attempted: int,
    n_failed_total: int,
) -> ReadResult:
    """Turn a finished sink into a Dataset (in memory or out-of-core)."""
    frame, store = sink.finish()
    if store is not None:
        dataset = Dataset.from_store(store, smiles_col=smiles_col)
    else:
        dataset = Dataset(frame if frame is not None else pd.DataFrame(), smiles_col=smiles_col)
    dataset.set_provenance(source=source, format=fmt)
    return ReadResult(
        dataset=dataset,
        failures=failures,
        n_attempted=n_attempted,
        n_failed_total=n_failed_total,
    )


def _size_warnings(dataset: Dataset, cfg) -> list[str]:
    warnings: list[str] = []
    if len(dataset) > cfg.thumbnails_max_rows:
        warnings.append(
            f"{len(dataset):,} rows: structure thumbnails are disabled above "
            f"{cfg.thumbnails_max_rows:,} rows (results remain fully usable)"
        )
    if dataset.out_of_core:
        warnings.append(
            f"{len(dataset):,} rows are held in the out-of-core store "
            f"(above the {cfg.in_memory_row_limit:,}-row in-memory limit)"
        )
    for message in warnings:
        dataset.add_warning(message)
    return warnings


# ---------------------------------------------------------------------------
# .smi / SMILES-text reader (streaming, P6.2)
# ---------------------------------------------------------------------------
def _text_encoding(path: Path) -> str:
    """Detect a BOM so a spreadsheet export still loads (P8.3)."""
    with open(path, "rb") as probe:
        head = probe.read(4)
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "utf-16"
    if head[:3] == b"\xef\xbb\xbf":
        return "utf-8-sig"
    return "utf-8"


def _too_many_atoms(mol) -> str | None:
    """Return a failure reason when *mol* exceeds ``config.max_molecule_atoms``."""
    from rdkitai.core.config import get_config

    limit = int(get_config().max_molecule_atoms)
    if limit <= 0:
        return None
    n_atoms = mol.GetNumAtoms()
    if n_atoms <= limit:
        return None
    return (
        f"Molecule has {n_atoms:,} atoms; the limit is {limit:,} "
        "(config.max_molecule_atoms)"
    )


def _split_smiles_line(line: str, delimiter: str | None) -> tuple[str, str]:
    """Split one ``SMILES<sep>name`` line (whitespace or an explicit delimiter)."""
    parts = line.split(delimiter, 1) if delimiter else line.split(None, 1)
    smile = parts[0].strip()
    name = parts[1].strip() if len(parts) > 1 else ""
    return smile, name


def iter_smiles_frames(
    path: str | Path,
    *,
    delimiter: str | None = None,
    has_header: bool = False,
    chunk_rows: int = STREAM_CHUNK_ROWS,
    name_col: int | None = None,
):
    """Yield ``(frame, failures, attempted)`` batches from a SMILES file.

    The conventional ``SMILES<TAB>name`` (or space-separated) layout keeps the
    identifier in a ``Name`` column instead of gluing it onto the SMILES string.
    RDKit parses the leading token and ignores the rest, so folding the name into
    the structure used to look correct while making two rows for the same
    molecule compare unequal (dedupe, digests) and exporting an invalid SMILES.
    """
    path = Path(path)
    from rdkit import Chem

    buffer: list[str] = []
    names: list[str] = []
    with_names = False
    decided = False
    failures: list[ParseFailure] = []
    attempted = 0
    with open(path, encoding=_text_encoding(path), errors="replace") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if has_header and line_number == 1:
                continue
            line = raw.strip()
            if not line:
                continue
            attempted += 1
            smile, name = _split_smiles_line(line, delimiter)
            if name_col is not None:
                fields = line.split(delimiter) if delimiter else line.split()
                if 0 <= name_col < len(fields):
                    name = fields[name_col]
            if not decided:
                # One decision per file, so every chunk has the same columns.
                with_names = bool(name)
                decided = True
            mol = Chem.MolFromSmiles(smile)
            if mol is None:
                failures.append(
                    ParseFailure(line=line_number, reason="Invalid SMILES", raw=line[:120])
                )
                continue
            oversized = _too_many_atoms(mol)
            if oversized is not None:
                failures.append(
                    ParseFailure(line=line_number, reason=oversized, raw=line[:120])
                )
                continue
            buffer.append(smile)
            names.append(name)
            if len(buffer) >= chunk_rows:
                frame = {"SMILES": buffer}
                if with_names:
                    frame["Name"] = names
                yield pd.DataFrame(frame), failures, attempted
                buffer = []
                names = []
                failures = []
    if buffer:
        frame = {"SMILES": buffer}
        if with_names:
            frame["Name"] = names
        yield pd.DataFrame(frame), failures, attempted
        return
    if failures:
        yield pd.DataFrame({"SMILES": []}), failures, attempted


def read_smiles(
    path: str | Path,
    delimiter: str | None = None,
    name_col: int | None = None,
    has_header: bool = False,
    *,
    out_of_core: bool | None = None,
    chunk_rows: int | None = None,
    progress: Callable[[int], None] | None = None,
    override_max_rows: bool = False,
) -> ReadResult:
    """Read SMILES (.smi or .txt), streaming above the in-memory row limit."""
    from rdkitai.engine.store import FrameSink

    path = Path(path)
    cfg, row_limit, batch = _loader_config(out_of_core, chunk_rows)
    sink = FrameSink(row_limit=row_limit, chunk_rows=batch)
    failures: list[ParseFailure] = []
    n_failed_total = 0
    loaded = 0

    for frame, batch_failures, _attempted in iter_smiles_frames(
        path,
        delimiter=delimiter,
        has_header=has_header,
        chunk_rows=batch,
        name_col=name_col,
    ):
        for failure in batch_failures:
            n_failed_total += 1
            if len(failures) < MAX_RECORDED_FAILURES:
                failures.append(failure)
        if len(frame):
            sink.add(frame)
            loaded += len(frame)
            if sink.rows > cfg.max_rows and not override_max_rows:
                raise RowLimitExceededError(
                    f"{path.name} exceeds config.max_rows={cfg.max_rows:,} rows; "
                    "raise the limit or pass override_max_rows=True"
                )
            if progress is not None:
                progress(sink.rows)

    result = _finish_streaming(
        sink,
        smiles_col="SMILES",
        source=str(path),
        fmt="SMILES",
        failures=failures,
        n_attempted=loaded + n_failed_total,
        n_failed_total=n_failed_total,
    )
    result.warnings = _size_warnings(result.dataset, cfg)
    return result


# ---------------------------------------------------------------------------
# .sdf reader (streaming, P6.2)
# ---------------------------------------------------------------------------
def iter_sdf_frames(path: str | Path, *, chunk_rows: int = STREAM_CHUNK_ROWS):
    """Yield ``(frame, failures, attempted)`` batches from an SDF, in order."""
    path = Path(path)
    from rdkit import Chem

    supplier = Chem.ForwardSDMolSupplier(
        str(path), sanitize=True, removeHs=True, strictParsing=False
    )
    smiles: list[str] = []
    properties: dict[str, list] = {}
    seen: list[str] = []
    failures: list[ParseFailure] = []
    attempted = 0

    def flush() -> pd.DataFrame:
        data: dict[str, object] = {"SMILES": list(smiles)}
        for name in seen:
            values = properties.get(name, [])
            data[name] = values + [None] * (len(smiles) - len(values))
        return pd.DataFrame(data)

    for index, mol in enumerate(supplier, start=1):
        attempted = index
        if mol is None:
            failures.append(ParseFailure(line=index, reason="SDF parse failed"))
            continue
        oversized = _too_many_atoms(mol)
        if oversized is not None:
            failures.append(ParseFailure(line=index, reason=oversized))
            continue
        try:
            smile = Chem.MolToSmiles(mol)
        except Exception:  # noqa: BLE001
            failures.append(ParseFailure(line=index, reason="MolToSmiles failed"))
            continue
        smiles.append(smile)
        for name in mol.GetPropNames(includePrivate=False, includeComputed=False):
            if name not in properties:
                properties[name] = [None] * (len(smiles) - 1)
                seen.append(name)
            try:
                value = mol.GetProp(name)
            except Exception:  # noqa: BLE001
                value = ""
            properties[name].append(value)
        if len(smiles) >= chunk_rows:
            yield flush(), failures, attempted
            smiles = []
            properties = {name: [] for name in seen}
            failures = []
    if smiles:
        yield flush(), failures, attempted
    elif failures:
        yield pd.DataFrame({"SMILES": []}), failures, attempted


def read_sdf(
    path: str | Path,
    *,
    out_of_core: bool | None = None,
    chunk_rows: int | None = None,
    progress: Callable[[int], None] | None = None,
    override_max_rows: bool = False,
) -> ReadResult:
    """Read an SDF, streaming records instead of materialising the file."""
    from rdkitai.engine.store import FrameSink

    path = Path(path)
    cfg, row_limit, batch = _loader_config(out_of_core, chunk_rows)
    sink = FrameSink(row_limit=row_limit, chunk_rows=batch)
    failures: list[ParseFailure] = []
    n_failed_total = 0
    attempted = 0

    for frame, batch_failures, batch_attempted in iter_sdf_frames(path, chunk_rows=batch):
        attempted = max(attempted, batch_attempted)
        for failure in batch_failures:
            n_failed_total += 1
            if len(failures) < MAX_RECORDED_FAILURES:
                failures.append(failure)
        if len(frame):
            sink.add(frame)
            if sink.rows > cfg.max_rows and not override_max_rows:
                raise RowLimitExceededError(
                    f"{path.name} exceeds config.max_rows={cfg.max_rows:,} rows; "
                    "raise the limit or pass override_max_rows=True"
                )
            if progress is not None:
                progress(sink.rows)

    result = _finish_streaming(
        sink,
        smiles_col="SMILES",
        source=str(path),
        fmt="SDF",
        failures=failures,
        n_attempted=attempted,
        n_failed_total=n_failed_total,
    )
    result.warnings = _size_warnings(result.dataset, cfg)
    return result


# ---------------------------------------------------------------------------
# .mol reader (single molecule)
# ---------------------------------------------------------------------------
def read_mol(path: str | Path) -> ReadResult:
    path = Path(path)
    from rdkit import Chem

    try:
        mol = Chem.MolFromMolFile(str(path), removeHs=False)
    except (OSError, Exception):
        mol = None
    if mol is None:
        return ReadResult(
            dataset=Dataset(pd.DataFrame({"SMILES": []})),
            failures=[ParseFailure(line=1, reason="Failed .mol parse")],
            n_attempted=1,
        )
    smile = Chem.MolToSmiles(mol)
    dataset = Dataset(pd.DataFrame({"SMILES": [smile]}), smiles_col="SMILES")
    dataset.set_provenance(source=str(path), format="MOL")
    return ReadResult(dataset=dataset, n_attempted=1)


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def write_smiles(dataset: Dataset, path: str | Path, header: bool = False) -> int:
    """Write ``SMILES`` (and ``Name`` when present) as one record per line.

    The name is part of the standard .smi layout, so dropping it silently loses
    the identifier a chemist uses to find the row again.
    """
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    columns = [dataset.smiles_col]
    has_name = "Name" in dataset.columns
    if has_name:
        columns.append("Name")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            if header:
                fh.write("\t".join(columns) + "\n")
            for chunk in dataset.iter_chunks(columns):
                smiles_values = chunk[dataset.smiles_col].tolist()
                if has_name:
                    name_values = chunk["Name"].tolist()
                    for smile, name in zip(smiles_values, name_values, strict=True):
                        fh.write(f"{smile}\t{'' if name is None else name}\n")
                else:
                    for smile in smiles_values:
                        fh.write(f"{smile}\n")
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return len(dataset)


#: Columns that must never be written as SDF properties (structure text).
_STRUCTURAL_COLUMNS = frozenset({"SMILES", "MolBlock", "SDF", "CDXML", "InChI", "InChIKey"})


def write_sdf(dataset: Dataset, path: str | Path, gen3d: bool = False) -> int:
    """Write the dataset as SDF with coordinates and all property fields.

    Defect 23: an SDF written from canonical SMILES alone has no coordinates, so
    viewers open a blank grid and the wedge (stereo) information is gone after
    the round-trip. Coordinates are therefore computed here, at export time —
    never stored in the dataset (P4.6) — and bonds are wedged from the stereo
    flags before writing.
    """
    path = Path(path)
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from rdkitai.engine.molecules import mol_from_smiles

    tmp = path.with_suffix(path.suffix + ".tmp")
    written = 0
    # Stream chunk by chunk: an out-of-core dataset is never materialised to
    # export it (P6.3).
    columns = [c for c in dataset.columns if c not in _STRUCTURAL_COLUMNS]
    smiles_col = dataset.smiles_col
    try:
        writer = Chem.SDWriter(str(tmp))
        try:
            for chunk in dataset.iter_chunks([smiles_col, *columns]):
                smiles_values = chunk[smiles_col].tolist()
                property_values = {column: chunk[column].tolist() for column in columns}
                for row, smile in enumerate(smiles_values):
                    mol = mol_from_smiles(smile)
                    if mol is None:
                        continue
                    mol = Chem.Mol(mol)
                    if gen3d:
                        try:
                            mol = Chem.AddHs(mol)
                            AllChem.EmbedMolecule(mol, randomSeed=42)
                            AllChem.MMFFOptimizeMolecule(mol)
                            mol = Chem.RemoveHs(mol)
                        except Exception:  # noqa: BLE001 — fall back to 2D below
                            pass
                    if mol.GetNumConformers() == 0:
                        AllChem.Compute2DCoords(mol)
                    Chem.WedgeMolBonds(mol, mol.GetConformer())
                    for column in columns:
                        value = property_values[column][row]
                        if value is None:
                            continue
                        try:
                            if value != value:  # NaN check, no pandas needed here
                                continue
                        except Exception:  # noqa: BLE001 — non-scalar value
                            pass
                        mol.SetProp(str(column), str(value))
                    mol.SetProp("SMILES", str(smile))
                    writer.write(mol)
                    written += 1
        finally:
            writer.close()
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return written
