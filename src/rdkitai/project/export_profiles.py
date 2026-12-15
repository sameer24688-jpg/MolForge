"""Two CSV profiles: the results table a chemist reads, and the full audit trail.

A finished library carries both kinds of column: the results (SMILES, name,
descriptors, scores, grade) and the engine's bookkeeping (``_rdkitai_flag``,
``_rdkitai_pka_source``, ...). Handing a colleague the bookkeeping is noise;
throwing it away destroys reproducibility. So the bundle writes both:

``short`` (``results.csv``)
    Identity columns first, then the scores in a fixed reading order. Every
    ``_rdkitai_*`` audit column is dropped. Nothing else is dropped: a column
    the user added themselves is their data, not ours to hide.
``audit`` (``results_full.csv``)
    Exactly the dataset as it stands, in the dataset's own column order — the
    file you reopen to reproduce a number.

The split is a *presentation* choice: both files hold the same rows, in the
same order, so a row index means the same thing in either.
"""

from __future__ import annotations

from collections.abc import Iterable

#: Prefix reserved for engine-derived audit columns (P3.1).
AUDIT_COLUMN_PREFIX = "_rdkitai_"

#: Valid profile names.
PROFILES: tuple[str, ...] = ("short", "audit")
#: Profile written to ``results.csv`` in a bundle.
DEFAULT_PROFILE = "short"

#: Columns that identify a row, in reading order.
IDENTITY_COLUMNS: tuple[str, ...] = ("SMILES", "Name", "ID", "CompoundID", "Ligand")

#: Result columns in the order a chemist reads them (only present ones are kept).
RESULT_COLUMNS: tuple[str, ...] = (
    "Formula",
    "MolecularWeight",
    "MW",
    "LogP",
    "CLogP",
    "LogD_pH7.4",
    "TPSA",
    "HBD",
    "HBA",
    "RotatableBonds",
    "QED",
    "Fsp3",
    "RingCount",
    "SA_Score",
    "CNS_MPO",
    "CNS_MPO_Pass",
    "BBB_Score",
    "CNS_Profile",
    "ChemClass",
    "DockingWeight",
    "Structural_Alerts",
    "Alert_Count",
    "Compound_Grade",
    "Grade_Rationale",
    "Docking_Ready",
    "Docking_Notes",
    "Docking_Score",
    "Composite_Score",
    "Docking_Rank",
    "Docking_Rank_Percentile",
    "GradeDockFlag",
)


def is_audit_column(column: str) -> bool:
    """True for an engine bookkeeping column that the short profile hides."""
    return column.startswith(AUDIT_COLUMN_PREFIX)


def _ordered(columns: list[str], preferred: Iterable[str]) -> list[str]:
    return [name for name in preferred if name in columns]


def profile_columns(columns: Iterable[str], profile: str = DEFAULT_PROFILE) -> list[str]:
    """Return the column list for *profile*, preserving every row.

    ``audit`` returns the columns unchanged. ``short`` moves the identity and
    result columns to the front in a fixed order and drops ``_rdkitai_*``.
    Unknown profile names raise, so a typo can never silently widen an export.
    """
    names = list(columns)
    if profile == "audit":
        return names
    if profile != "short":
        raise ValueError(f"unknown export profile {profile!r}; known: {list(PROFILES)}")
    visible = [name for name in names if not is_audit_column(name)]
    head = _ordered(visible, IDENTITY_COLUMNS) + _ordered(visible, RESULT_COLUMNS)
    seen = set(head)
    return head + [name for name in visible if name not in seen]
