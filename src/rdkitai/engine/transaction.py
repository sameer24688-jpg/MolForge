"""Atomic operation execution and uniform failure triage (P2.6).

Every registry operation runs against a transaction clone. If the handler
raises or is cancelled, the clone is discarded and the caller's dataset is
untouched — same DataFrame values, row ids, history, columns and lineage
(invariant I14). On success the clone's state is adopted in place, so the
whole operation commits atomically.

Failure triage is uniform across parse, standardization and filter failures:
``{row_id, smiles, stage, reason}``, capped at 5 000 records per operation with
the full counts retained. Records live in the history entry that produced them
and can be exported with :func:`write_failures_csv`.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids an import cycle
    from rdkitai.engine.dataset import Dataset

#: Maximum per-row failure records kept in one history entry (defect 22).
DEFAULT_FAILURE_CAP = 5_000
#: Stable CSV column order for ``*.failures.csv``.
FAILURE_FIELDS = ("op", "row_id", "smiles", "stage", "reason")


@dataclass(frozen=True)
class FailureRecord:
    """One triage entry: which row failed, at which stage, and why."""

    row_id: int
    smiles: str
    stage: str
    reason: str
    op: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "smiles": self.smiles,
            "stage": self.stage,
            "reason": self.reason,
            "op": self.op,
        }


class FailureCollector:
    """Collect per-row failures with a hard cap and full stage counts.

    ``n_total`` always counts every failure; ``records`` holds at most
    ``cap`` entries, so a 1 M-row failure set cannot dominate memory.
    """

    def __init__(self, op: str = "", cap: int = DEFAULT_FAILURE_CAP) -> None:
        self.op = op
        self.cap = max(0, int(cap))
        self._records: list[FailureRecord] = []
        self._counts: Counter[str] = Counter()
        self.n_total = 0

    def add(self, row_id: int, smiles: Any, stage: str, reason: str) -> None:
        self.n_total += 1
        self._counts[str(stage)] += 1
        if len(self._records) < self.cap:
            self._records.append(
                FailureRecord(
                    row_id=int(row_id),
                    smiles="" if smiles is None else str(smiles),
                    stage=str(stage),
                    reason=str(reason),
                    op=self.op,
                )
            )

    @property
    def records(self) -> list[FailureRecord]:
        return list(self._records)

    @property
    def truncated(self) -> bool:
        return self.n_total > len(self._records)

    def summary(self) -> dict[str, Any]:
        """History-ready payload; empty counters are still explicit."""
        return {
            "failures": [record.as_dict() for record in self._records],
            "failures_by_stage": dict(sorted(self._counts.items())),
            "n_failure_records": self.n_total,
            "failures_truncated": self.truncated,
        }


def run_atomic(
    dataset: Dataset,
    handler: Callable[[Dataset, dict[str, Any]], Dataset],
    params: dict[str, Any],
) -> Dataset:
    """Run *handler* on a clone and adopt its state only if it returns.

    A row-producing handler that returns a *different* dataset leaves the input
    untouched (its own contract, I16). Any exception — including
    ``CancelledError`` — propagates without committing.
    """
    working = dataset._transaction_clone()
    result = handler(working, params)
    if result is None or result is dataset:
        result = working
    if result is working:
        dataset._adopt_transaction(working)
        return dataset
    return result


def failure_rows(dataset: Dataset) -> list[dict[str, Any]]:
    """Flatten every failure record in the dataset history, in op order."""
    rows: list[dict[str, Any]] = []
    for entry in dataset.history:
        records = entry.params.get("failures") or []
        for record in records:
            row = dict(record)
            if not row.get("op"):
                row["op"] = entry.name
            rows.append({field: row.get(field, "") for field in FAILURE_FIELDS})
    return rows


def write_failures_csv(dataset: Dataset, path: str | Path) -> int:
    """Write the session's triage records to ``*.failures.csv``; return the count."""
    import pandas as pd

    from rdkitai.engine.io_tabular import escape_spreadsheet_formulas

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = failure_rows(dataset)
    safe_rows = escape_spreadsheet_formulas(pd.DataFrame(rows)).to_dict("records")
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FAILURE_FIELDS))
        writer.writeheader()
        writer.writerows(safe_rows)
    return len(rows)
