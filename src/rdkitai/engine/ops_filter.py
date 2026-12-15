"""Filter operations.

Every filter keeps or removes rows and records, per removed row, *why* it was
removed. The report is stored in the Dataset history (``removed`` list) so the
plan preview and the exported script can reproduce the exact reasoning.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import REGISTRY, Op, op_schema, param


def _apply_filter(
    ds: Dataset,
    keep: Callable[[int], bool],
    reason: Callable[[int], str],
    name: str,
    **params: Any,
) -> Dataset:
    """Apply a per-row keep predicate, recording removal reasons."""
    mask = [keep(i) for i in range(len(ds))]
    reasons = [reason(i) if not mask[i] else "" for i in range(len(ds))]
    return ds.filter_with_report(mask, name, reasons=reasons, **params)


# ---------------------------------------------------------------------------
# Per-row predicate helpers
# ---------------------------------------------------------------------------
def _mol_ok(i: int, ds: Dataset) -> bool:
    return i < len(ds.mols) and ds.mols[i] is not None


def _violations(m) -> int:
    from rdkit.Chem import Descriptors, rdMolDescriptors

    v = 0
    if Descriptors.MolWt(m) > 500:
        v += 1
    if Descriptors.MolLogP(m) > 5:
        v += 1
    if rdMolDescriptors.CalcNumHBD(m) > 5:
        v += 1
    if rdMolDescriptors.CalcNumHBA(m) > 10:
        v += 1
    return v


def _veber_violations(m) -> int:
    from rdkit.Chem import rdMolDescriptors

    v = 0
    if rdMolDescriptors.CalcTPSA(m) > 140:
        v += 1
    if rdMolDescriptors.CalcNumRotatableBonds(m) > 10:
        v += 1
    return v


def _pains_hits(m) -> int:
    if m is None:
        return 0
    from rdkit.Chem import FilterCatalog

    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    catalog = FilterCatalog.FilterCatalog(params)
    try:
        return len(catalog.GetMatches(m))
    except Exception:
        return 0


def _lipinski_reason(mol) -> str:
    n = _violations(mol)
    return "" if n == 0 else f"{n} Lipinski violations"


def _veber_reason(mol) -> str:
    n = _veber_violations(mol)
    return "" if n == 0 else f"{n} Veber violations"


_PAINS_CATALOG = None


def _pains_reason(mol) -> str:
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        from rdkit.Chem import FilterCatalog

        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS_CATALOG = FilterCatalog.FilterCatalog(params)
    try:
        hits = len(_PAINS_CATALOG.GetMatches(mol))
    except Exception:  # noqa: BLE001 — a catalogue failure must not drop rows
        hits = 0
    return "" if hits == 0 else f"{hits} PAINS alerts"


def _alerts_reason(mol, name: str) -> str:
    from rdkitai.engine.filters import alerts

    return "; ".join(alerts(name, mol))


def _chunk_mol_reasons(smiles_chunk: list, reason_fn: Callable[[Any], str]) -> list:
    """Worker: return one reason string per SMILES (``None`` = unparseable)."""
    from rdkitai.engine.molecules import mol_from_smiles

    out: list[str | None] = []
    for smiles in smiles_chunk:
        mol = mol_from_smiles(smiles)
        if mol is None:
            out.append(None)
            continue
        try:
            out.append(reason_fn(mol))
        except Exception:  # noqa: BLE001 — treat as a violation, never crash the run
            out.append("rule evaluation failed")
    return out


def _filter_by_reason(
    ds: Dataset,
    reason_fn: Callable[[Any], str],
    name: str,
    rule: str,
) -> Dataset:
    """Chunked filter: keep rows whose reason string is empty (P2.3)."""
    from functools import partial

    from rdkitai.core.config import get_config
    from rdkitai.engine.executor import map_chunks

    cfg = get_config()
    results = map_chunks(
        ds.smiles_list(),
        partial(_chunk_mol_reasons, reason_fn=reason_fn),
        chunk_size=cfg.chunk_size,
        n_jobs=cfg.n_jobs,
    )
    mask: list[bool] = []
    reasons: list[str] = []
    for reason in results:
        if reason is None:
            mask.append(False)
            reasons.append("unparseable molecule")
        else:
            keep = reason == ""
            mask.append(keep)
            reasons.append("" if keep else reason)
    return ds.filter_with_report(mask, name, reasons=reasons, rule=rule)


# ---------------------------------------------------------------------------
# Filter handlers
# ---------------------------------------------------------------------------
def op_filter_lipinski(ds: Dataset, params: dict[str, Any]) -> Dataset:
    return _filter_by_reason(ds, _lipinski_reason, "filter_lipinski", "Lipinski Ro5")


def op_filter_veber(ds: Dataset, params: dict[str, Any]) -> Dataset:
    return _filter_by_reason(ds, _veber_reason, "filter_veber", "Veber")


def op_filter_pains(ds: Dataset, params: dict[str, Any]) -> Dataset:
    return _filter_by_reason(ds, _pains_reason, "filter_pains", "PAINS")


def op_filter_valid(ds: Dataset, params: dict[str, Any]) -> Dataset:
    from rdkitai.engine.molecules import mol_from_smiles

    smiles = ds.smiles_list()
    mask = [mol_from_smiles(s) is not None for s in smiles]
    reasons = ["unparseable molecule" if not ok else "" for ok in mask]
    return ds.filter_with_report(mask, "filter_valid", reasons=reasons)


# ---------------------------------------------------------------------------
# Industrial rule-set filters (SMARTS + property based)
# ---------------------------------------------------------------------------
def _rule_set_handler(name: str, docstring: str) -> Callable[[Dataset, dict[str, Any]], Dataset]:
    from functools import partial

    reason_fn = partial(_alerts_reason, name=name)

    def handler(ds: Dataset, params: dict[str, Any]) -> Dataset:
        return _filter_by_reason(ds, reason_fn, f"filter_{name}", name)

    return handler

    handler.__name__ = f"op_filter_{name}"
    return handler


def _range_handler(
    column: str,
    name: str,
    docstring: str,
    param_name: str = "column",
) -> Callable[[Dataset, dict[str, Any]], Dataset]:
    def handler(ds: Dataset, params: dict[str, Any]) -> Dataset:
        import pandas as pd

        from rdkitai.engine.view_filters import numeric_range_mask

        col = params.get(param_name, column)
        lo = params.get("min")
        hi = params.get("max")
        invert = bool(params.get("invert", False))
        keep_missing = bool(params.get("keep_missing", False))
        if col not in ds.columns:
            raise ValueError(f"Column {col!r} not in dataset columns {ds.columns}")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"min ({lo}) is greater than max ({hi})")

        # Column projection: only this column is read, so a large library is
        # never materialised just to filter on one number (P6.3).
        values = pd.to_numeric(ds.column(col), errors="coerce")

        # An entirely missing column is usually a wrong column or an
        # un-computed descriptor, so refuse it -- but only on an unfiltered
        # view. After a prior filter the all-missing column can be the
        # legitimate residue (the live mask simply shows no rows), and raising
        # there broke "commit reproduces the visible rows" (G4.4 / G-I2).
        if len(values) and values.isna().all():
            if any(str(entry.name).startswith("filter_") for entry in ds.history):
                ds.add_warning(
                    f"Column {col!r} has no values in the filtered view; "
                    "compute it first (e.g. compute_mw) before filtering on it"
                )
            else:
                raise ValueError(
                    f"Column {col!r} has no values; compute it first "
                    "(e.g. compute_mw) before filtering on it"
                )

        mask = numeric_range_mask(
            values, lo, hi, invert=invert, keep_missing=keep_missing
        )

        reasons: list[str] = []
        for index, ok in enumerate(mask):
            if ok:
                reasons.append("")
                continue
            raw = values.iloc[index]
            if pd.isna(raw):
                reasons.append(f"{col} is missing")
            elif invert:
                reasons.append(f"{col}={float(raw)} within range (inverted)")
            elif lo is not None and float(raw) < lo:
                reasons.append(f"{col}={float(raw)} < min {lo}")
            elif hi is not None and float(raw) > hi:
                reasons.append(f"{col}={float(raw)} > max {hi}")
            else:
                reasons.append(f"out of range for {col}")

        return ds.filter_with_report(
            mask.tolist(),
            name,
            reasons=reasons,
            column=col,
            min=lo,
            max=hi,
            invert=invert,
            keep_missing=keep_missing,
        )

    handler.__name__ = f"op_{name}"
    return handler


_RANGE_SCHEMA = op_schema(
    {
        "column": param(
            "string",
            tier="routine",
            default="MW",
            group="Column",
            help="Numeric column to filter on (compute it first).",
        ),
        "min": param(
            "number",
            tier="routine",
            minimum=-1e9,
            maximum=1e9,
            group="Range",
            help="Keep rows with value >= min.",
        ),
        "max": param(
            "number",
            tier="routine",
            minimum=-1e9,
            maximum=1e9,
            group="Range",
            help="Keep rows with value <= max.",
        ),
        "invert": param(
            "boolean",
            tier="advanced",
            default=False,
            group="Range",
            help="Keep rows outside [min, max] instead of inside.",
        ),
        "keep_missing": param(
            "boolean",
            tier="advanced",
            default=False,
            group="Range",
            help="Keep rows whose value is missing (NaN / empty).",
        ),
    }
)


def _column_values(ds: Dataset, column: str) -> pd.Series:  # noqa: F821
    import pandas as pd

    if column not in ds.columns:
        raise ValueError(f"Column {column!r} not in dataset columns {ds.columns}")
    return pd.Series(ds.column(column).tolist())


def op_filter_category(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Keep rows whose categorical value is in a selected set."""
    from rdkitai.engine.view_filters import category_mask

    col = params["column"]
    values = list(params.get("values", []))
    invert = bool(params.get("invert", False))
    series = _column_values(ds, col)
    mask = category_mask(series, set(values), invert=invert)
    reasons = [
        ""
        if keep
        else f"{col}={series.iloc[i]!r} not in selected values"
        for i, keep in enumerate(mask)
    ]
    return ds.filter_with_report(
        mask.tolist(),
        "filter_category",
        reasons=reasons,
        column=col,
        values=values,
        invert=invert,
    )


def op_filter_text(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Keep rows whose text value matches a pattern."""
    from rdkitai.engine.view_filters import text_mask

    col = params["column"]
    pattern = params["pattern"]
    mode = params.get("mode", "contains")
    case = bool(params.get("case", False))
    invert = bool(params.get("invert", False))
    series = _column_values(ds, col)
    mask = text_mask(series, pattern, mode=mode, case=case, invert=invert)
    reasons = [
        "" if keep else f"{col} does not match {pattern!r}"
        for keep in mask
    ]
    return ds.filter_with_report(
        mask.tolist(),
        "filter_text",
        reasons=reasons,
        column=col,
        pattern=pattern,
        mode=mode,
        case=case,
        invert=invert,
    )


def op_filter_keys(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Keep rows whose key value is in a selected set."""
    from rdkitai.engine.view_filters import keys_mask

    col = params["column"]
    values = list(params.get("values", []))
    if len(values) > 100_000:
        raise ValueError(
            "filter_keys supports at most 100,000 values; "
            "use a category or text filter instead"
        )
    series = _column_values(ds, col)
    mask = keys_mask(series, set(values))
    reasons = [
        "" if keep else f"{col}={series.iloc[i]!r} not in key selection"
        for i, keep in enumerate(mask)
    ]
    return ds.filter_with_report(
        mask.tolist(),
        "filter_keys",
        reasons=reasons,
        column=col,
        values=values,
    )


def register() -> None:
    REGISTRY.register_many(
        [
            Op(
                name="filter_lipinski",
                schema=op_schema({}),
                handler=op_filter_lipinski,
                docstring="Remove molecules that violate Lipinski's Rule of Five.",
                category="filter",
                tier="routine",
            ),
            Op(
                name="filter_veber",
                schema=op_schema({}),
                handler=op_filter_veber,
                docstring="Remove molecules that violate Veber's bioavailability rules.",
                category="filter",
                tier="routine",
            ),
            Op(
                name="filter_pains",
                schema=op_schema({}),
                handler=op_filter_pains,
                docstring="Remove molecules with PAINS substructure alerts.",
                category="filter",
                tier="routine",
            ),
            Op(
                name="filter_valid",
                schema=op_schema({}),
                handler=op_filter_valid,
                docstring="Remove rows whose molecule failed to parse.",
                category="filter",
                tier="routine",
            ),
            Op(
                name="filter_numeric_range",
                schema=_RANGE_SCHEMA,
                handler=_range_handler(
                    "MW", "filter_numeric_range", "Filter by numeric column range."
                ),
                docstring="Keep rows where a numeric column is within [min, max].",
                category="filter",
                tier="advanced",
            ),
            Op(
                name="filter_category",
                schema=op_schema(
                    {
                        "column": param(
                            "string",
                            tier="advanced",
                            group="Column",
                            help="Column whose categorical values to select from.",
                        ),
                        "values": param(
                            "array",
                            items={"type": "string"},
                            tier="advanced",
                            group="Selection",
                            help="Category values to keep.",
                        ),
                        "invert": param(
                            "boolean",
                            tier="advanced",
                            default=False,
                            group="Selection",
                            help="Keep rows NOT in the selected values.",
                        ),
                    },
                    ["column", "values"],
                ),
                handler=op_filter_category,
                docstring="Keep rows whose categorical value is in a selected set.",
                category="filter",
                tier="advanced",
            ),
            Op(
                name="filter_text",
                schema=op_schema(
                    {
                        "column": param(
                            "string",
                            tier="advanced",
                            group="Column",
                            help="Text column to match against.",
                        ),
                        "pattern": param(
                            "string",
                            tier="advanced",
                            group="Pattern",
                            help="Text, exact string or regex to match.",
                        ),
                        "mode": param(
                            "string",
                            tier="advanced",
                            default="contains",
                            enum=["contains", "exact", "regex"],
                            group="Pattern",
                            help="How to match: contains, exact or regex.",
                        ),
                        "case": param(
                            "boolean",
                            tier="advanced",
                            default=False,
                            group="Pattern",
                            help="Case-sensitive matching (default is insensitive).",
                        ),
                        "invert": param(
                            "boolean",
                            tier="advanced",
                            default=False,
                            group="Pattern",
                            help="Keep rows that do NOT match.",
                        ),
                    },
                    ["column", "pattern"],
                ),
                handler=op_filter_text,
                docstring="Keep rows whose text value matches a pattern.",
                category="filter",
                tier="advanced",
            ),
            Op(
                name="filter_keys",
                schema=op_schema(
                    {
                        "column": param(
                            "string",
                            tier="advanced",
                            group="Column",
                            help="Key column to select from (e.g. an ID column).",
                        ),
                        "values": param(
                            "array",
                            items={"type": ["string", "number", "integer"]},
                            tier="advanced",
                            group="Selection",
                            help="Key values to keep (at most 100,000).",
                        ),
                    },
                    ["column", "values"],
                ),
                handler=op_filter_keys,
                docstring="Keep rows whose key value is in a selected set.",
                category="filter",
                tier="advanced",
            ),
        ]
    )

    from rdkitai.engine.filters import ALL_RULE_SETS

    for name in ALL_RULE_SETS:
        REGISTRY.register(
            Op(
                name=f"filter_{name}",
                schema=op_schema({}),
                handler=_rule_set_handler(
                    name, f"Remove molecules matching the {name} rule set."
                ),
                docstring=f"Remove molecules that trigger the {name} rule-set alerts.",
                category="filter",
                tier="advanced",
            )
        )
