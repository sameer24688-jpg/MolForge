"""Tabular file I/O: .csv and .tsv with SMILES-column selection.

Reading streams in batches so a large CSV never sits in memory twice (P6.2);
writing streams chunk by chunk so an out-of-core dataset is never materialised
to export it (P6.3).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_molecular import (
    ParseFailure,
    ReadResult,
    RowLimitExceededError,
    _loader_config,
    _size_warnings,
)

logger = logging.getLogger(__name__)

#: Leading characters a spreadsheet treats as the start of a formula.
_FORMULA_START = re.compile(r"^[\s]*[=+@\t\r]")
#: A dash-starting cell is only dangerous when it is not a plain number.
_PLAIN_NUMBER = re.compile(r"^\s*-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*$")


def _needs_formula_guard(value: object) -> bool:
    """True for a text cell a spreadsheet would evaluate as a formula."""
    if not isinstance(value, str) or not value:
        return False
    if _FORMULA_START.match(value):
        return True
    return value.startswith("-") and not _PLAIN_NUMBER.match(value)


def escape_spreadsheet_formulas(frame: pd.DataFrame) -> pd.DataFrame:
    """Prefix formula-looking text cells with an apostrophe (CSV injection).

    A molecule name such as ``=HYPERLINK("http://x","click")`` or ``@SUM(A1)``
    is data, but Excel and LibreOffice execute it on open. The apostrophe is the
    spreadsheet text marker, so the cell is displayed unchanged while the export
    stays inert. Numeric cells and plain negative numbers are untouched.
    """
    guarded = frame
    for column in frame.columns:
        series = frame[column]
        if not (series.dtype == object or pd.api.types.is_string_dtype(series)):
            continue
        text = series.astype("string")
        mask = text.map(_needs_formula_guard, na_action="ignore").fillna(False).astype(bool)
        if not mask.any():
            continue
        if guarded is frame:
            guarded = frame.copy()
        guarded[column] = text.where(~mask, "'" + text)
    return guarded


def _resolve_smiles_column(requested: str, columns: list[str]) -> str:
    """Map the requested structure column onto the header actually present.

    Real exports spell it ``smiles``, ``Smiles`` (ChEMBL) or ``CanonicalSMILES``
    (PubChem). Only an unambiguous match is taken; otherwise the request is
    returned unchanged and the caller reports the missing column.
    """
    if requested in columns:
        return requested
    same = [c for c in columns if str(c).lower() == requested.lower()]
    if len(same) == 1:
        return same[0]
    containing = [c for c in columns if "smiles" in str(c).lower()]
    if len(containing) == 1:
        return containing[0]
    return requested


def read_csv(
    path: str | Path,
    smiles_col: str = "SMILES",
    delimiter: str = ",",
    encoding: str = "utf-8-sig",
    *,
    out_of_core: bool | None = None,
    chunk_rows: int | None = None,
    progress: Callable[[int], None] | None = None,
    override_max_rows: bool = False,
    _fallback_used: bool = False,
) -> ReadResult:
    """Read a delimited tabular file into a Dataset, streaming in batches.

    Excel on a Western-locale Windows machine writes CSV as cp1252, so a file
    with any accented name fails to decode as UTF-8. That used to drop the whole
    table (0 rows) instead of the file being read; when the UTF-8 assumption is
    wrong the read is retried as cp1252 and the substitution is reported as a
    warning.
    """
    from rdkitai.engine.store import FrameSink

    path = Path(path)
    failures: list[ParseFailure] = []
    cfg, row_limit, batch = _loader_config(out_of_core, chunk_rows)

    try:
        batches = pd.read_csv(
            path,
            sep=delimiter,
            encoding=encoding,
            dtype=str,
            keep_default_na=False,
            chunksize=batch,
        )
    except UnicodeDecodeError:
        return _retry_with_cp1252(
            path,
            smiles_col,
            delimiter,
            encoding,
            out_of_core=out_of_core,
            chunk_rows=chunk_rows,
            progress=progress,
            override_max_rows=override_max_rows,
            fallback_used=_fallback_used,
            failures=failures,
        )
    except Exception as exc:  # noqa: BLE001 - reported as a parse failure
        return ReadResult(
            dataset=Dataset(pd.DataFrame()),
            failures=[ParseFailure(line=0, reason=str(exc))],
            n_attempted=0,
        )

    sink = FrameSink(row_limit=row_limit, chunk_rows=batch)
    attempted = 0
    tried_first = False
    try:
        for frame in batches:
            if not tried_first:
                tried_first = True
                smiles_col = _resolve_smiles_column(smiles_col, list(frame.columns))
                if smiles_col not in frame.columns:
                    # Fail closed: a table with no SMILES column cannot become a
                    # molecule dataset, and returning the rows would look like a
                    # successful load with an empty structure column.
                    failures.append(
                        ParseFailure(
                            line=0,
                            reason=(
                                f"Column '{smiles_col}' not found in "
                                f"{list(frame.columns)}"
                            ),
                        )
                    )
                    ds = Dataset(pd.DataFrame())
                    ds.set_provenance(source=str(path), format="CSV")
                    return ReadResult(
                        dataset=ds, failures=failures, n_attempted=len(frame)
                    )
            attempted += len(frame)
            sink.add(frame)
            if sink.rows > cfg.max_rows and not override_max_rows:
                raise RowLimitExceededError(
                    f"{path.name} exceeds config.max_rows={cfg.max_rows:,} rows; "
                    "raise the limit or pass override_max_rows=True"
                )
            if progress is not None:
                progress(sink.rows)
    except RowLimitExceededError:
        raise
    except UnicodeDecodeError:
        return _retry_with_cp1252(
            path,
            smiles_col,
            delimiter,
            encoding,
            out_of_core=out_of_core,
            chunk_rows=chunk_rows,
            progress=progress,
            override_max_rows=override_max_rows,
            fallback_used=_fallback_used,
            failures=failures,
        )
    except Exception as exc:  # noqa: BLE001 — ragged input is a reported failure
        # pandas raises while tokenising a malformed row; report it instead of
        # crashing (the pre-streaming reader behaved the same way).
        return ReadResult(
            dataset=Dataset(pd.DataFrame()),
            failures=[*failures, ParseFailure(line=0, reason=str(exc))],
            n_attempted=attempted,
        )

    data_frame, store = sink.finish()
    if not tried_first:
        return ReadResult(dataset=Dataset(pd.DataFrame()), failures=failures, n_attempted=0)
    if store is not None:
        dataset = Dataset.from_store(store, smiles_col=smiles_col)
    else:
        dataset = Dataset(
            data_frame if data_frame is not None else pd.DataFrame(),
            smiles_col=smiles_col,
        )
    dataset.set_provenance(
        source=str(path), format="CSV" if delimiter == "," else "TSV"
    )
    result = ReadResult(dataset=dataset, failures=failures, n_attempted=attempted)
    result.warnings = _size_warnings(dataset, cfg)
    return result


def _retry_with_cp1252(
    path: Path,
    smiles_col: str,
    delimiter: str,
    encoding: str,
    *,
    out_of_core: bool | None,
    chunk_rows: int | None,
    progress: Callable[[int], None] | None,
    override_max_rows: bool,
    fallback_used: bool,
    failures: list[ParseFailure],
) -> ReadResult:
    """Re-read as cp1252 once when the UTF-8 assumption was wrong."""
    normalized = encoding.lower().replace("-", "").replace("_", "")
    if fallback_used or normalized not in {"utf8", "utf8sig"}:
        return ReadResult(
            dataset=Dataset(pd.DataFrame()),
            failures=[
                *failures,
                ParseFailure(
                    line=0,
                    reason=(
                        f"{path.name} is not valid {encoding} and could not be "
                        "decoded as cp1252 either"
                    ),
                ),
            ],
            n_attempted=0,
        )
    result = read_csv(
        path,
        smiles_col=smiles_col,
        delimiter=delimiter,
        encoding="cp1252",
        out_of_core=out_of_core,
        chunk_rows=chunk_rows,
        progress=progress,
        override_max_rows=override_max_rows,
        _fallback_used=True,
    )
    result.warnings = [
        *result.warnings,
        f"{path.name} is not UTF-8; decoded as cp1252. Re-save as UTF-8 to "
        "silence this warning.",
    ]
    return result


def read_tsv(
    path: str | Path,
    smiles_col: str = "SMILES",
    *,
    out_of_core: bool | None = None,
    chunk_rows: int | None = None,
    progress: Callable[[int], None] | None = None,
    override_max_rows: bool = False,
) -> ReadResult:
    """Read a TSV file."""
    return read_csv(
        path,
        smiles_col=smiles_col,
        delimiter="\t",
        out_of_core=out_of_core,
        chunk_rows=chunk_rows,
        progress=progress,
        override_max_rows=override_max_rows,
    )


def write_csv(
    dataset: Dataset,
    path: str | Path,
    delimiter: str = ",",
    encoding: str = "utf-8",
    *,
    guard_formulas: bool = True,
    columns: list[str] | None = None,
) -> int:
    """Write dataset to CSV/TSV via a temp file + atomic replace, streaming.

    Text cells that a spreadsheet would evaluate (``=``, ``+``, ``@``, tab,
    carriage return, or a non-numeric ``-``) are prefixed with ``'`` unless
    *guard_formulas* is false. *columns* projects the output; the projection is
    pushed down to the store, so an out-of-core library is still never
    materialised.
    """
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    written = 0
    try:
        with open(tmp, "w", encoding=encoding, newline="") as handle:
            header_written = False
            for chunk in dataset.iter_chunks(columns):
                if guard_formulas:
                    chunk = escape_spreadsheet_formulas(chunk)
                chunk.to_csv(
                    handle, sep=delimiter, index=False, header=not header_written
                )
                header_written = True
                written += len(chunk)
            if not header_written:
                header = columns if columns is not None else dataset.columns
                pd.DataFrame(columns=header).to_csv(
                    handle, sep=delimiter, index=False
                )
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return written


def write_tsv(dataset: Dataset, path: str | Path) -> int:
    """Write dataset to TSV."""
    return write_csv(dataset, path, delimiter="\t")
