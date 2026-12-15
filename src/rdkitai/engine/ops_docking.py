"""Docking operations — readiness, score import, and the composite ranking.

MolForge never runs a docking engine (no receptor, no box, no GPU queue). These
three operations cover what a screening workflow actually needs around a
docking run that happened elsewhere:

``assess_docking_readiness``
    Say, per molecule, whether a 3D pose can be generated at all — undefined
    stereocentres and salts are the two reasons a docking run silently loses
    ligands. Optionally embeds an ETKDG conformer to prove it.
``import_docking_scores``
    Read a Vina PDBQT / Glide CSV / generic score table and join it onto the
    library by identifier. The file path is a **UI-only** parameter: an AI plan
    may never carry one (I17), so docking can only be attached deliberately.
``compute_composite_score``
    Combine the docking rank with the pre-docking ligand score using the
    molecule's :data:`~rdkitai.engine.scorecard.DOCKING_WEIGHTS` confidence, and
    flag where the two disagree (hidden gems, grade/dock conflicts).
"""

from __future__ import annotations

from typing import Any

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import REGISTRY, Op, op_schema, param

#: Below this heavy-atom count a "pose" is meaningless.
MIN_HEAVY_ATOMS = 3

#: Grade letters that make a good docking result a *surprise*, and vice versa.
WEAK_GRADES = frozenset({"C", "D"})
STRONG_GRADES = frozenset({"A", "B"})


def _add_columns(
    ds: Dataset,
    name: str,
    params: dict[str, Any],
    columns: dict[str, list],
    dtypes: dict[str, str],
    detail: dict[str, Any] | None = None,
) -> Dataset:
    """Append *columns* as derived data, then record one history entry."""
    import pandas as pd

    from rdkitai.engine.dataset import Operation

    n_before = len(ds)
    for column, values in columns.items():
        ds.add_column(
            column,
            pd.array(values, dtype=dtypes.get(column, "string")),
            record=False,
            derived_op=name,
            derived_params=dict(params),
        )
    entry: dict[str, Any] = {"columns": list(columns), **(detail or {})}
    ds._history.append(Operation(name, entry, n_before, len(ds)))
    return ds


def _fragments(mol) -> list:
    from rdkit import Chem

    return list(Chem.GetMolFrags(mol, asMols=False))


# ---------------------------------------------------------------------------
# assess_docking_readiness
# ---------------------------------------------------------------------------
def _undefined_stereo_count(mol) -> int:
    from rdkit import Chem

    try:
        found = Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False
        )
    except Exception:  # noqa: BLE001
        return 0
    return sum(1 for _idx, label in found if label == "?")


def _embed_conformer(mol, seed: int) -> tuple[bool, int, str]:
    """ETKDG-embed one conformer; return ``(ok, n_conformers, note)``."""
    from rdkit.Chem import AllChem

    try:
        work = AllChem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        if AllChem.EmbedMolecule(work, params) != 0:
            return (False, 0, "ETKDG embed failed")
    except Exception as exc:  # noqa: BLE001 — reported, never fatal
        return (False, 0, f"ETKDG embed failed: {exc}")
    try:
        AllChem.MMFFOptimizeMolecule(work)
    except Exception:  # noqa: BLE001 — a force-field miss still leaves a usable pose
        return (True, 1, "MMFF optimisation skipped")
    return (True, 1, "")


def op_assess_docking_readiness(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Report, per molecule, whether a docking pose can be generated."""
    embed = bool(params.get("embed", False))
    seed = int(params.get("seed", 42))
    ready: list[bool] = []
    notes: list[str] = []
    conformers: list[int | None] = []
    n_ready = 0
    for i in range(len(ds)):
        mol = ds.mol_at(i)
        if mol is None:
            ready.append(False)
            notes.append("unparseable SMILES")
            conformers.append(None)
            continue
        problems: list[str] = []
        if len(_fragments(mol)) > 1:
            problems.append("mixture: strip salts first")
        heavy = mol.GetNumHeavyAtoms()
        if heavy < MIN_HEAVY_ATOMS:
            problems.append(f"{heavy} heavy atom(s) < {MIN_HEAVY_ATOMS}")
        undefined = _undefined_stereo_count(mol)
        if undefined:
            problems.append(f"{undefined} undefined stereocentre(s)")
        if not problems and embed:
            ok, count, note = _embed_conformer(mol, seed)
            conformers.append(count)
            if not ok or note:
                problems.append(note)
        else:
            conformers.append(int(mol.GetNumConformers()))
        is_ready = not problems
        ready.append(is_ready)
        notes.append("; ".join(problems))
        if is_ready:
            n_ready += 1
    return _add_columns(
        ds,
        "assess_docking_readiness",
        params,
        {
            "Docking_Ready": ready,
            "Docking_Notes": notes,
            "NumConformers": conformers,
        },
        {
            "Docking_Ready": "boolean",
            "Docking_Notes": "string",
            "NumConformers": "Int64",
        },
        {"n_ready": n_ready, "embedded": embed},
    )


# ---------------------------------------------------------------------------
# import_docking_scores
# ---------------------------------------------------------------------------
def op_import_docking_scores(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Join an external docking result file onto the library by identifier."""
    from rdkitai.engine.docking import (
        match_id_column,
        merge_scores,
        parse_docking_file,
    )

    path = params.get("path")
    if not path:
        raise ValueError(
            "import_docking_scores needs a 'path' to a Vina/Glide/docking score file"
        )
    parsed = parse_docking_file(path)
    id_column = match_id_column(list(ds.columns), params.get("id_column"))
    identifiers = [str(value) for value in ds.column(id_column).tolist()]
    values, report = merge_scores(identifiers, parsed.frame)
    report.engine = parsed.engine
    report.id_column = id_column

    detail: dict[str, Any] = {
        "engine": parsed.engine,
        "id_column": id_column,
        "matched": report.matched,
        "n_rows": len(ds),
        "n_unmatched": len(report.unmatched_rows),
        "n_unused_scores": len(report.unused_scores),
        "n_skipped_in_file": len(parsed.skipped),
        # A partial match is a warning the user must see, not a silent gap.
        "unmatched_ids": report.unmatched_rows[:10],
        "unused_scores": report.unused_scores[:10],
    }
    return _add_columns(
        ds,
        "import_docking_scores",
        params,
        {
            "Docking_Score": values,
            "Docking_Engine": [parsed.engine] * len(ds),
        },
        {"Docking_Score": "Float64", "Docking_Engine": "string"},
        detail,
    )


# ---------------------------------------------------------------------------
# compute_composite_score
# ---------------------------------------------------------------------------
def _minmax(values: list[float | None]) -> list[float | None]:
    present = [value for value in values if value is not None]
    if not present:
        return [None] * len(values)
    low, high = min(present), max(present)
    if high == low:
        return [0.5 if value is not None else None for value in values]
    return [
        None if value is None else (value - low) / (high - low) for value in values
    ]


def _grade_letter(text: Any) -> str:
    return str(text).strip()[:1].upper()


def _grade_flags(grade: str, percentile: float | None) -> str:
    """Classify agreement between the pre-docking grade and the docking rank."""
    if percentile is None or not grade:
        return "neutral"
    if grade in WEAK_GRADES and percentile < 25.0:
        return "hidden_gem"
    if grade in STRONG_GRADES and percentile > 75.0:
        return "grade_dock_conflict"
    return "neutral"


def _ligand_scores(ds: Dataset) -> tuple[list[float | None], str]:
    """Pre-docking ligand score: the grade when available, else QED."""
    if "Compound_Grade" in ds.columns:
        order = {"A": 1.0, "B": 0.8, "C": 0.5, "D": 0.3}
        grades = [_grade_letter(value) for value in ds.column("Compound_Grade").tolist()]
        return ([order.get(letter) for letter in grades], "Compound_Grade")
    if "QED" in ds.columns:
        values: list[float | None] = []
        for raw in ds.column("QED").tolist():
            try:
                values.append(float(raw))
            except (TypeError, ValueError):
                values.append(None)
        return (values, "QED")
    raise ValueError(
        "compute_composite_score needs a pre-docking ligand score: run "
        "compute_compound_grade or compute_qed first"
    )


def op_compute_composite_score(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Blend normalised docking and ligand scores using DockingWeight."""
    if "Docking_Score" not in ds.columns:
        raise ValueError(
            "compute_composite_score needs column 'Docking_Score'; import docking "
            "results first (import_docking_scores)"
        )
    ligand, ligand_source = _ligand_scores(ds)
    if "DockingWeight" in ds.columns:
        weights: list[float] = []
        for raw in ds.column("DockingWeight").tolist():
            try:
                weights.append(float(raw))
            except (TypeError, ValueError):
                weights.append(0.5)
    else:
        weights = [0.5] * len(ds)
    docking: list[float | None] = []
    for raw in ds.column("Docking_Score").tolist():
        try:
            docking.append(float(raw))
        except (TypeError, ValueError):
            docking.append(None)

    # Docking convention: a more negative score binds better, so flip the sign
    # before ranking and normalising.
    flipped: list[float | None] = [
        None if value is None else -value for value in docking
    ]
    norm_ligand = _minmax(ligand)
    norm_docking = _minmax(flipped)
    composite: list[float | None] = []
    for index, weight in enumerate(weights):
        ligand_value = norm_ligand[index]
        docking_value = norm_docking[index]
        if ligand_value is None or docking_value is None:
            composite.append(None)
            continue
        composite.append((1.0 - weight) * ligand_value + weight * docking_value)

    ranked = sorted(
        (value, index) for index, value in enumerate(flipped) if value is not None
    )
    ranks: list[int | None] = [None] * len(ds)
    percentiles: list[float | None] = [None] * len(ds)
    n_scored = len(ranked)
    # Best (largest flipped score) is rank 1; percentile 0 is the best pose.
    for rank, (_value, index) in enumerate(reversed(ranked), start=1):
        ranks[index] = rank
        percentiles[index] = (
            0.0 if n_scored == 1 else (rank - 1) / (n_scored - 1) * 100.0
        )

    grades = (
        [_grade_letter(value) for value in ds.column("Compound_Grade").tolist()]
        if "Compound_Grade" in ds.columns
        else [""] * len(ds)
    )
    flags = [
        _grade_flags(grade, pct)
        for grade, pct in zip(grades, percentiles, strict=False)
    ]
    return _add_columns(
        ds,
        "compute_composite_score",
        params,
        {
            "Norm_Ligand_Score": norm_ligand,
            "Norm_Docking_Score": norm_docking,
            "Composite_Score": composite,
            "Docking_Rank": ranks,
            "Docking_Rank_Percentile": percentiles,
            "GradeDockFlag": flags,
        },
        {
            "Norm_Ligand_Score": "Float64",
            "Norm_Docking_Score": "Float64",
            "Composite_Score": "Float64",
            "Docking_Rank": "Int64",
            "Docking_Rank_Percentile": "Float64",
            "GradeDockFlag": "string",
        },
        {
            "ligand_source": ligand_source,
            "n_scored": n_scored,
            "n_hidden_gem": flags.count("hidden_gem"),
            "n_conflict": flags.count("grade_dock_conflict"),
        },
    )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
def register() -> None:
    REGISTRY.register_many(
        [
            Op(
                name="assess_docking_readiness",
                schema=op_schema(
                    {
                        "embed": param(
                            "boolean",
                            tier="routine",
                            default=False,
                            group="Embedding",
                            help=(
                                "Also try an ETKDG embed to prove a pose can be "
                                "generated (slower)."
                            ),
                        ),
                        "seed": param(
                            "integer",
                            tier="advanced",
                            default=42,
                            minimum=0,
                            maximum=2147483647,
                            group="Embedding",
                            help="ETKDG seed; the same seed gives the same pose.",
                        ),
                    }
                ),
                handler=op_assess_docking_readiness,
                docstring=(
                    "Report per molecule whether a 3D docking pose is obtainable "
                    "(salts, size, undefined stereocentres), optionally embedding one."
                ),
                category="docking",
                tier="routine",
            ),
            Op(
                name="import_docking_scores",
                schema=op_schema(
                    {
                        "path": param(
                            "string",
                            tier="advanced",
                            group="Source",
                            help=(
                                "Vina PDBQT output, Glide CSV, or any table with an "
                                "id column and a score column. UI-only."
                            ),
                        ),
                        "id_column": param(
                            "string",
                            tier="advanced",
                            group="Matching",
                            help=(
                                "Dataset column holding the ligand identifier "
                                "(default: Name, ID, CompoundID, Ligand or Molecule)."
                            ),
                        ),
                    }
                ),
                handler=op_import_docking_scores,
                docstring=(
                    "Join an external docking result file onto the library by ligand "
                    "identifier, reporting unmatched rows and unused scores."
                ),
                category="docking",
                tier="advanced",
            ),
            Op(
                name="compute_composite_score",
                schema=op_schema({}),
                handler=op_compute_composite_score,
                docstring=(
                    "Rank by a weighted composite of the docking score and the "
                    "pre-docking grade/QED, and flag hidden gems and grade-dock "
                    "conflicts (needs Docking_Score)."
                ),
                category="docking",
                tier="advanced",
            ),
        ]
    )
