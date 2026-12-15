"""Scaffold operations: scaffold variants, series summary, R-group decomposition."""

from __future__ import annotations

from typing import Any

from rdkitai.engine.dataset import Dataset, Operation
from rdkitai.engine.registry import REGISTRY, Op, op_schema, param

_EMPTY = op_schema({})


def _scaffold(mol, scaffold_type: str) -> str:
    """Return the scaffold SMILES for one molecule; ``""`` when none exists."""
    if mol is None:
        return ""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    try:
        if scaffold_type == "murcko":
            return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
        if scaffold_type == "generic_framework":
            scaf = MurckoScaffold.GetScaffoldForMol(mol)
            return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaf))
        if scaffold_type == "ring_only":
            return _ring_only(mol)
    except Exception:
        return ""
    raise ValueError(f"unknown scaffold_type {scaffold_type!r}")


def _ring_only(mol) -> str:
    from rdkit import Chem

    ring_info = mol.GetRingInfo()
    ring_atoms: set[int] = set()
    for ring in ring_info.AtomRings():
        ring_atoms.update(ring)
    if not ring_atoms:
        return ""
    rw = Chem.RWMol()
    idx_map: dict[int, int] = {}
    for atom in mol.GetAtoms():
        if atom.GetIdx() in ring_atoms:
            idx_map[atom.GetIdx()] = rw.AddAtom(Chem.Atom(atom.GetAtomicNum()))
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in ring_atoms and j in ring_atoms:
            rw.AddBond(idx_map[i], idx_map[j], bond.GetBondType())
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolToSmiles(out, canonical=True)


# ---------------------------------------------------------------------------
# compute_scaffold_variant
# ---------------------------------------------------------------------------
def op_compute_scaffold_variant(ds: Dataset, params: dict[str, Any]) -> Dataset:
    scaffold_type = params.get("scaffold_type", "murcko")
    column = params.get("column", f"Scaffold_{scaffold_type}")
    values = [_scaffold(m, scaffold_type) for m in ds.mols]
    op_params = {"scaffold_type": scaffold_type, "column": column}
    ds.add_column(
        column,
        values,
        record=False,
        derived_op="compute_scaffold_variant",
        derived_params=op_params,
    )
    ds._history.append(Operation("compute_scaffold_variant", op_params, len(ds), len(ds)))
    return ds


# ---------------------------------------------------------------------------
# summarize_scaffold_series
# ---------------------------------------------------------------------------
def op_summarize_scaffold_series(ds: Dataset, params: dict[str, Any]) -> Dataset:
    id_column = params.get("id_column")
    min_series_size = params.get("min_series_size", 2)

    from collections import Counter, defaultdict

    scaffolds = [_scaffold(m, "murcko") for m in ds.mols]
    counts = Counter(scaffolds)
    members: dict[str, list] = defaultdict(list)
    for i, scaffold in enumerate(scaffolds):
        if not scaffold:
            continue
        member = ds.df[id_column].iloc[i] if id_column and id_column in ds.df.columns else i
        members[scaffold].append(member)

    series = [
        {"scaffold": s, "count": counts[s], "rows": members[s]}
        for s in sorted(counts)
        if s and counts[s] >= min_series_size
    ]
    n_singletons = sum(1 for s, c in counts.items() if s and c < min_series_size)

    ds._history.append(
        Operation(
            "summarize_scaffold_series",
            {
                "series": series,
                "n_series": len(series),
                "n_singletons": n_singletons,
                "min_series_size": min_series_size,
            },
            len(ds),
            len(ds),
        )
    )
    return ds


# ---------------------------------------------------------------------------
# rgroup_decompose (row-producing — I16)
# ---------------------------------------------------------------------------
def op_rgroup_decompose(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Decompose molecules against a core SMARTS into R-group columns.

    Row-producing: the output dataset has one row per matched molecule
    (``n_output = n_matched``). ``n_unmatched`` and ``n_failed`` are recorded;
    the input dataset is never modified.
    """
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import rdRGroupDecomposition

    core_smarts = params["core_smarts"]
    core = Chem.MolFromSmarts(core_smarts)
    if core is None:
        raise ValueError(f"Invalid core SMARTS: {core_smarts!r}")

    from rdkitai.engine.transaction import FailureCollector

    decomp = rdRGroupDecomposition.RGroupDecomposition([core])
    n_unmatched = 0
    n_failed = 0
    failures = FailureCollector("rgroup_decompose")
    smiles = ds.smiles_list()
    for i, mol in enumerate(ds.mols):
        if mol is None:
            n_failed += 1
            failures.add(
                ds.row_ids[i],
                smiles[i] if i < len(smiles) else "",
                "parse",
                "unparseable SMILES",
            )
            continue
        try:
            if decomp.Add(mol) < 0:
                n_unmatched += 1
        except Exception:
            n_failed += 1
            failures.add(
                ds.row_ids[i],
                smiles[i] if i < len(smiles) else "",
                "rgroup",
                "R-group decomposition failed",
            )

    decomp.Process()
    columns = decomp.GetRGroupsAsColumns()
    data = {
        key: [Chem.MolToSmiles(mol) if mol is not None else None for mol in values]
        for key, values in columns.items()
    }
    df = pd.DataFrame(data)
    smiles_col = "Core" if "Core" in df.columns else None
    output = Dataset(df, smiles_col=smiles_col) if smiles_col else Dataset(df)
    n_output = len(output)
    detail: dict[str, Any] = {
        "core_smarts": core_smarts,
        "n_output": n_output,
        "n_unmatched": n_unmatched,
        "n_failed": n_failed,
    }
    if failures.n_total:
        detail.update(failures.summary())
    output._history.append(
        Operation(
            "rgroup_decompose",
            detail,
            len(ds),
            n_output,
            input_params=dict(params),
        )
    )
    return output


def _schema(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return op_schema(props, required)


def register() -> None:
    REGISTRY.register_many(
        [
            Op(
                name="compute_scaffold_variant",
                schema=_schema(
                    {
                        "scaffold_type": param(
                            "string",
                            tier="routine",
                            default="murcko",
                            enum=["murcko", "generic_framework", "ring_only"],
                            group="Scaffold",
                            help="Scaffold definition.",
                        ),
                        "column": param(
                            "string",
                            tier="advanced",
                            group="Column",
                            help="Defaults to Scaffold_<type>.",
                        ),
                    }
                ),
                handler=op_compute_scaffold_variant,
                docstring=(
                    "Compute a scaffold column: murcko, generic_framework, or ring_only."
                ),
                category="descriptors",
                tier="advanced",
            ),
            Op(
                name="summarize_scaffold_series",
                schema=_schema(
                    {
                        "id_column": param(
                            "string",
                            tier="routine",
                            group="Column",
                            help="Optional identifier column used in the series rows.",
                        ),
                        "min_series_size": param(
                            "integer",
                            tier="routine",
                            default=2,
                            minimum=1,
                            maximum=1_000_000,
                            unit="molecules",
                            group="Series",
                            help="Groups smaller than this are singletons.",
                        ),
                    }
                ),
                handler=op_summarize_scaffold_series,
                docstring="Summarize scaffold series (groups of >= min_series_size).",
                category="transform",
                tier="routine",
            ),
            Op(
                name="rgroup_decompose",
                schema=_schema(
                    {
                        "core_smarts": param(
                            "string",
                            tier="routine",
                            group="Pattern",
                            help="Core SMARTS the R-groups are defined against.",
                        )
                    },
                    ["core_smarts"],
                ),
                handler=op_rgroup_decompose,
                docstring=(
                    "Decompose molecules into R-groups against a core SMARTS. "
                    "Row-producing: output rows = matched molecules."
                ),
                category="transform",
                tier="advanced",
                output="new_dataset",
                row_producing=True,
            ),
        ]
    )
