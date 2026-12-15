"""Transform operations: dedupe, sort, column manipulation.

All transforms mutate the Dataset in place (recording history) so the GUI
undo stack can snapshot and restore them.
"""

from __future__ import annotations

from typing import Any

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import REGISTRY, Op, op_schema, param, param_any


def _inchikeys(ds: Dataset) -> list[str | None]:
    from rdkit.Chem import inchi

    out: list[str | None] = []
    for mol in ds.mols:
        if mol is None:
            out.append(None)
            continue
        try:
            out.append(inchi.MolToInchiKey(mol))
        except Exception:
            out.append(None)
    return out


def _dedupe_keys(ds: Dataset, key: str) -> list[str | None]:
    if key == "canonical_smiles":
        from rdkit import Chem

        return [
            Chem.MolToSmiles(m, canonical=True) if m is not None else None for m in ds.mols
        ]
    if key == "inchikey":
        return _inchikeys(ds)
    if key == "scaffold":
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        out: list[str | None] = []
        for m in ds.mols:
            if m is None:
                out.append(None)
                continue
            try:
                scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
            except Exception:
                scaf = ""
            out.append(scaf or None)  # empty scaffold never dedupes
        return out
    raise ValueError(f"unknown dedupe key {key!r}")


def op_dedupe(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Remove duplicate molecules by a configurable key (first kept)."""
    key = params.get("key", "canonical_smiles")
    keys = _dedupe_keys(ds, key)

    groups: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        if k is None:
            continue
        groups.setdefault(k, []).append(i)

    mask = [True] * len(ds)
    reasons = [""] * len(ds)
    duplicate_groups: list[dict[str, Any]] = []
    for k, rows in groups.items():
        if len(rows) < 2:
            continue
        representative = rows[0]
        duplicate_groups.append(
            {
                "group_id": len(duplicate_groups),
                "representative_row": representative,
                "rows": rows,
                "key": k,
            }
        )
        for r in rows[1:]:
            mask[r] = False
            reasons[r] = f"duplicate {key} of row {representative}"

    return ds.filter_with_report(
        mask, "dedupe", reasons=reasons, by=key, duplicate_groups=duplicate_groups
    )


def op_sort(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Sort by one or more columns."""
    columns = params["columns"]
    if isinstance(columns, str):
        columns = [columns]
    for col in columns:
        if col not in ds.columns:
            raise ValueError(f"Column {col!r} not in dataset columns {ds.columns}")
    ascending = params.get("ascending", True)
    return ds.sort(columns, name="sort", ascending=ascending)


def op_add_column(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Add a constant or per-row column."""
    from rdkitai.engine.dataset import Operation

    column = params["column"]
    value = params.get("value")
    n_before = len(ds)
    ds.add_column(column, [value] * n_before, record=False)
    # History name must match the registry key so test_export can replay it.
    ds._history.append(
        Operation(
            "add_constant_column",
            {"column": column, "value": value},
            n_before,
            len(ds),
        )
    )
    return ds


def op_drop_column(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Drop one or more columns."""
    columns = params["columns"]
    if isinstance(columns, str):
        columns = [columns]
    for col in columns:
        if col == ds.smiles_col:
            raise ValueError("Cannot drop the SMILES column")
    return ds.drop_columns(columns)


def op_rename_column(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Rename a column."""
    old = params["old"]
    new = params["new"]
    if old not in ds.columns:
        raise ValueError(f"Column {old!r} not in dataset columns {ds.columns}")
    return ds.rename_column(old, new)


def op_merge(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Merge a second Dataset provided in params (used programmatically)."""
    other = params.get("dataset")
    if other is None:
        raise ValueError("merge requires a 'dataset' parameter")
    return ds.merge(other, name="merge_datasets")


_SCHEMA: dict[str, Any] = op_schema({})


def register() -> None:
    REGISTRY.register_many(
        [
            Op(
                name="dedupe",
                schema=op_schema(
                    {
                        "key": param(
                            "string",
                            tier="routine",
                            default="canonical_smiles",
                            enum=["canonical_smiles", "inchikey", "scaffold"],
                            group="Key",
                            help="Duplicate key; InChIKey is slower but standard-chemistry.",
                        )
                    }
                ),
                handler=op_dedupe,
                docstring=(
                    "Remove duplicate molecules by key (canonical_smiles, "
                    "inchikey, or scaffold), keeping the first occurrence."
                ),
                category="transform",
                tier="routine",
            ),
            Op(
                name="sort",
                schema=op_schema(
                    {
                        "columns": param_any(
                            [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ],
                            tier="routine",
                            default=["SMILES"],
                            group="Column",
                            help="Column(s) to sort by.",
                        ),
                        "ascending": param(
                            "boolean", tier="routine", default=True, group="Order"
                        ),
                    },
                    ["columns"],
                ),
                handler=op_sort,
                docstring="Sort rows by one or more columns.",
                category="transform",
                tier="routine",
            ),
            Op(
                name="add_constant_column",
                schema=op_schema(
                    {
                        "column": param(
                            "string",
                            tier="routine",
                            default="NewColumn",
                            group="Column",
                            help="Name of the new column.",
                        ),
                        "value": param_any(
                            [
                                {"type": "string"},
                                {"type": "number", "minimum": -1e12, "maximum": 1e12},
                                {"type": "boolean"},
                                {"type": "null"},
                            ],
                            tier="advanced",
                            group="Value",
                            help="Constant scalar value.",
                        ),
                    },
                    ["column"],
                ),
                handler=op_add_column,
                docstring="Add a new column filled with a constant value.",
                category="transform",
                tier="advanced",
            ),
            Op(
                name="drop_columns",
                schema=op_schema(
                    {
                        "columns": param_any(
                            [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ],
                            tier="routine",
                            default=[],
                            group="Column",
                            help="Column(s) to drop (SMILES is protected).",
                        )
                    },
                    ["columns"],
                ),
                handler=op_drop_column,
                docstring="Drop one or more columns (SMILES is protected).",
                category="transform",
                tier="advanced",
            ),
            Op(
                name="rename_column",
                schema=op_schema(
                    {
                        "old": param(
                            "string", tier="routine", default="", group="Column"
                        ),
                        "new": param(
                            "string", tier="routine", default="", group="Column"
                        ),
                    },
                    ["old", "new"],
                ),
                handler=op_rename_column,
                docstring="Rename a column.",
                category="transform",
                tier="advanced",
            ),
            Op(
                name="merge_datasets",
                schema=_SCHEMA,
                handler=op_merge,
                docstring="Merge another dataset below the current one (programmatic use).",
                category="transform",
                tier="advanced",
                row_producing=True,
            ),
        ]
    )
