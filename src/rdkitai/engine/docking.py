"""Read docking scores produced elsewhere (AutoDock Vina, Glide, generic CSV).

MolForge does not dock: docking needs a receptor, a box and minutes-to-hours of
compute, none of which belong in a screening table. What it *can* do is take
the scores a docking run already produced and put them where the ranking can
use them.

Three input shapes are recognised, chosen by content rather than by file
extension (a Vina log is often saved as ``.txt`` and a Glide export as ``.csv``):

``pdbqt``
    A multi-model Vina output: ``MODEL``/``ENDMDL`` blocks whose
    ``REMARK VINA RESULT:`` line holds the affinity. The ligand name comes from
    a ``REMARK  Name = ...`` line when present, else the model number.
``table``
    A delimited table with a recognisable identifier column (``title``,
    ``Name``, ``ID``, ``CompoundID``, ``ligand``...) and a recognisable score
    column (``r_i_docking_score``, ``docking score``, ``affinity`` ...). This
    covers Glide CSV exports and hand-made Vina summaries.

Every parser returns the same frame — ``Docking_ID``, ``Docking_Score`` (raw,
more negative is better), ``Docking_Engine`` — so the caller never has to know
which engine produced the file.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

#: Column names accepted as the per-ligand identifier, in preference order.
ID_COLUMNS: tuple[str, ...] = (
    "docking_id",
    "compoundid",
    "compound_id",
    "title",
    "name",
    "ligand",
    "mol_id",
    "id",
    "molecule",
)
#: Column names accepted as the docking score, in preference order.
SCORE_COLUMNS: tuple[str, ...] = (
    "r_i_docking_score",
    "docking_score",
    "dockingscore",
    "docking score",
    "vina_affinity",
    "glide_score",
    "affinity",
    "score",
    "binding_energy",
    "kcal/mol",
)

_VINA_RESULT = re.compile(
    r"REMARK\s+VINA\s+RESULT:\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE
)
_PDBQT_NAME = re.compile(
    r"^REMARK\s+(?:Name|Ligand|Compound)\s*=\s*(\S+)", re.IGNORECASE
)
_DELIMITERS = (",", "\t", ";")


class DockingParseError(ValueError):
    """Raised when a docking file has no usable identifiers or scores."""


@dataclass
class DockingScores:
    """Parsed docking results plus what the parser had to ignore."""

    frame: pd.DataFrame
    engine: str = "unknown"
    skipped: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.frame)


def _normalise(text: Any) -> str:
    return str(text).strip().lower()


def _pick_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lookup = {_normalise(column).replace(" ", "_"): column for column in columns}
    for candidate in candidates:
        key = candidate.replace(" ", "_")
        if key in lookup:
            return lookup[key]
    return None


def _looks_numeric(text: str) -> bool:
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True


# ---------------------------------------------------------------------------
# Vina PDBQT output
# ---------------------------------------------------------------------------
def parse_vina_pdbqt(text: str) -> DockingScores:
    """Parse a multi-model Vina ``--out`` PDBQT file."""
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    name: str | None = None
    score: float | None = None
    model = 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("MODEL"):
            model += 1
            name = None
            score = None
            continue
        match = _PDBQT_NAME.match(stripped)
        if match:
            name = match.group(1)
            continue
        match = _VINA_RESULT.search(stripped)
        if match:
            try:
                score = float(match.group(1))
            except ValueError:
                score = None
            continue
        if stripped.upper().startswith("ENDMDL"):
            if score is None:
                skipped.append(name or f"model:{model}")
            else:
                rows.append(
                    {
                        "Docking_ID": name or f"model:{model}",
                        "Docking_Score": score,
                        "Docking_Engine": "vina",
                    }
                )
            continue
    if score is not None and not rows:
        rows.append(
            {
                "Docking_ID": name or "model:1",
                "Docking_Score": score,
                "Docking_Engine": "vina",
            }
        )
    if not rows:
        raise DockingParseError(
            "no 'REMARK VINA RESULT' lines found; is this a Vina PDBQT output?"
        )
    return DockingScores(frame=pd.DataFrame(rows), engine="vina", skipped=skipped)


# ---------------------------------------------------------------------------
# Delimited tables (Glide CSV, Vina summaries, hand-made sheets)
# ---------------------------------------------------------------------------
def _sniff_delimiter(text: str) -> str | None:
    sample = "\n".join(text.splitlines()[:5])
    if not sample.strip():
        return None
    for delimiter in _DELIMITERS:
        if delimiter in sample:
            return delimiter
    return None


def _detect_engine(columns: list[str], path: Path) -> str:
    lowered = {_normalise(column) for column in columns}
    if {"r_i_docking_score", "r_i_glide_gscore"} & lowered:
        return "glide"
    if {"vina_affinity", "affinity"} & lowered:
        return "vina"
    name = path.name.lower()
    for engine in ("vina", "glide", "autodock", "smina", "gnina"):
        if engine in name:
            return engine
    return "unknown"


def parse_table(path: Path, text: str) -> DockingScores:
    """Parse a delimited table of ligand id -> docking score."""
    delimiter = _sniff_delimiter(text)
    if delimiter is None:
        raise DockingParseError(
            f"{path.name} is neither a Vina PDBQT output nor a delimited table"
        )
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise DockingParseError(f"{path.name} has no data rows")
    header = [cell.strip() for cell in rows[0]]
    id_column = _pick_column(header, ID_COLUMNS)
    score_column = _pick_column(header, SCORE_COLUMNS)
    if id_column is None or score_column is None:
        raise DockingParseError(
            f"{path.name}: need an identifier column (one of {list(ID_COLUMNS)}) "
            f"and a score column (one of {list(SCORE_COLUMNS)}); found {header}"
        )
    id_index = header.index(id_column)
    score_index = header.index(score_column)
    engine = _detect_engine(header, path)

    parsed: list[dict[str, Any]] = []
    skipped: list[str] = []
    for row in rows[1:]:
        if max(id_index, score_index) >= len(row):
            skipped.append(",".join(row))
            continue
        ligand = row[id_index].strip()
        cell = row[score_index].strip()
        if not ligand:
            skipped.append(",".join(row))
            continue
        if not _looks_numeric(cell):
            skipped.append(ligand)
            continue
        parsed.append(
            {
                "Docking_ID": ligand,
                "Docking_Score": float(cell),
                "Docking_Engine": engine,
            }
        )
    if not parsed:
        raise DockingParseError(
            f"{path.name}: no rows had both an identifier and a numeric score"
        )
    return DockingScores(frame=pd.DataFrame(parsed), engine=engine, skipped=skipped)


def parse_docking_file(path: str | Path) -> DockingScores:
    """Parse a docking result file, detecting the format from its content."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        # Missing/unreadable paths must surface as DockingParseError so the GUI
        # and registry treat them like any other bad input, not as a crash.
        raise DockingParseError(f"cannot read {path}: {exc}") from exc
    if not text.strip():
        raise DockingParseError(f"{path.name} is empty")
    if _VINA_RESULT.search(text) or re.search(r"^MODEL", text, re.MULTILINE):
        return parse_vina_pdbqt(text)
    return parse_table(path, text)


# ---------------------------------------------------------------------------
# Attaching scores to a dataset
# ---------------------------------------------------------------------------
#: Dataset columns tried as the join key when the caller names none.
DEFAULT_ID_COLUMN_CANDIDATES: tuple[str, ...] = (
    "Name",
    "ID",
    "CompoundID",
    "Ligand",
    "Molecule",
)


def match_id_column(columns: list[str], requested: str | None) -> str:
    """Return the dataset column to join docking scores on.

    Raises:
        DockingParseError: when the caller named a column that does not exist,
            or no identifier-like column is present. Guessing (for example by
            row order) would silently attach the wrong pose to the wrong
            molecule.
    """
    if requested:
        if requested not in columns:
            raise DockingParseError(
                f"id column {requested!r} is not in the dataset; available: {columns}"
            )
        return requested
    for candidate in DEFAULT_ID_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
    raise DockingParseError(
        "no identifier column to match docking results on "
        f"(tried {list(DEFAULT_ID_COLUMN_CANDIDATES)}); name one explicitly"
    )


@dataclass
class DockingAttachReport:
    """What happened when docking scores were joined onto the dataset."""

    matched: int = 0
    unmatched_rows: list[str] = field(default_factory=list)
    unused_scores: list[str] = field(default_factory=list)
    engine: str = "unknown"
    id_column: str = ""


def merge_scores(
    dataset_ids: list[str],
    scores: pd.DataFrame,
) -> tuple[list[float | None], DockingAttachReport]:
    """Look up a score per dataset id; report both sides of a partial match."""
    lookup: dict[str, float] = {}
    duplicate_ids: set[str] = set()
    for ligand, value in zip(scores["Docking_ID"], scores["Docking_Score"], strict=False):
        key = _normalise(ligand)
        if key in lookup:
            duplicate_ids.add(key)
            continue
        lookup[key] = float(value)

    report = DockingAttachReport()
    values: list[float | None] = []
    used: set[str] = set()
    for raw_id in dataset_ids:
        key = _normalise(raw_id)
        if key in lookup and key not in duplicate_ids:
            values.append(lookup[key])
            used.add(key)
            report.matched += 1
        else:
            values.append(None)
            report.unmatched_rows.append(str(raw_id))
    report.unused_scores = sorted(set(lookup) - used)
    return values, report
