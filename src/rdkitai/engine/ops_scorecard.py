"""Scorecard operations — screening scores that need no model file.

Each op here appends one or more *derived* columns (lineage recorded via
``derived_op``) and keeps every row, so a scorecard can be built inside a
preset without changing the library. The chemistry lives in
:mod:`rdkitai.engine.scorecard`; this module is only the op/handler plumbing.
"""

from __future__ import annotations

from typing import Any

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import REGISTRY, Op, op_schema, param

#: Default rule sets behind ``Structural_Alerts``.
DEFAULT_ALERT_RULE_SETS: tuple[str, ...] = ("brenk", "pains")


def _alert_rule_sets() -> list[str]:
    """Every rule set ``flag_structural_alerts`` can run (PAINS first)."""
    from rdkitai.engine.filters import ALERT_RULE_SETS

    return list(ALERT_RULE_SETS)


# ---------------------------------------------------------------------------
# Shared row helpers
# ---------------------------------------------------------------------------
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
        dtype = dtypes.get(column, "string")
        ds.add_column(
            column,
            pd.array(values, dtype=dtype),
            record=False,
            derived_op=name,
            derived_params=dict(params),
        )
    entry: dict[str, Any] = {"columns": list(columns), **(detail or {})}
    ds._history.append(Operation(name, entry, n_before, len(ds)))
    return ds


def _logp(mol) -> float | None:
    from rdkit.Chem import Descriptors

    try:
        return float(Descriptors.MolLogP(mol))
    except Exception:  # noqa: BLE001
        return None


def _logd_at(mol, ph: float) -> float | None:
    from rdkitai.engine.logd import compute_logd

    try:
        value, _flag = compute_logd(mol, float(ph))
    except Exception:  # noqa: BLE001
        return None
    return value


def _column_float(ds: Dataset, column: str, index: int) -> float | None:
    """Read one float from a dataset column, or ``None`` when absent/blank."""
    if column not in ds.columns:
        return None
    try:
        value = ds.column(column).iloc[index]
    except Exception:  # noqa: BLE001
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number  # NaN -> None


def _column_text(ds: Dataset, column: str, index: int) -> str:
    """Read one string from a dataset column, or ``""`` when absent/blank."""
    import pandas as pd

    if column not in ds.columns:
        return ""
    try:
        value = ds.column(column).iloc[index]
    except Exception:  # noqa: BLE001
        return ""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):  # non-scalar cell
        return str(value)
    return str(value)


# ---------------------------------------------------------------------------
# compute_sa_score
# ---------------------------------------------------------------------------
def op_compute_sa_score(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Synthetic accessibility for every molecule (``SA_Score``)."""
    from rdkitai.engine.scorecard import sa_score

    values: list[float | None] = []
    n_missing = 0
    for i in range(len(ds)):
        value = sa_score(ds.mol_at(i))
        values.append(value)
        if value is None:
            n_missing += 1
    return _add_columns(
        ds,
        "compute_sa_score",
        params,
        {"SA_Score": values},
        {"SA_Score": "Float64"},
        {"n_missing": n_missing},
    )


# ---------------------------------------------------------------------------
# compute_cns_mpo
# ---------------------------------------------------------------------------
def op_compute_cns_mpo(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """CNS-MPO desirability sum plus its >= 4 pass flag."""
    from rdkit.Chem import Descriptors, rdMolDescriptors

    from rdkitai.engine.scorecard import CNS_MPO_THRESHOLD, cns_mpo, reference_pka

    ph = float(params.get("pH", 7.4))
    logd_column = f"LogD_pH{ph:g}"
    scores: list[float | None] = []
    passes: list[bool | None] = []
    n_missing = 0
    for i in range(len(ds)):
        mol = ds.mol_at(i)
        if mol is None:
            scores.append(None)
            passes.append(None)
            n_missing += 1
            continue
        logd = _column_float(ds, logd_column, i)
        if logd is None:
            logd = _logd_at(mol, ph)
        try:
            hbd = float(rdMolDescriptors.CalcNumHBD(mol))
            tpsa = float(rdMolDescriptors.CalcTPSA(mol))
            mw = float(Descriptors.MolWt(mol))
        except Exception:  # noqa: BLE001
            scores.append(None)
            passes.append(None)
            n_missing += 1
            continue
        _basic, _acidic = reference_pka(mol)
        value = cns_mpo(_logp(mol), logd, mw, tpsa, hbd, _basic)
        scores.append(value)
        passes.append(None if value is None else value >= CNS_MPO_THRESHOLD)
        if value is None:
            n_missing += 1
    return _add_columns(
        ds,
        "compute_cns_mpo",
        params,
        {"CNS_MPO": scores, "CNS_MPO_Pass": passes},
        {"CNS_MPO": "Float64", "CNS_MPO_Pass": "boolean"},
        {"logd_column": logd_column, "n_missing": n_missing},
    )


# ---------------------------------------------------------------------------
# compute_bbb_score
# ---------------------------------------------------------------------------
def op_compute_bbb_score(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Gupta 2019 BBB score (0-6) from structure-derived inputs."""
    from rdkit.Chem import Descriptors, rdMolDescriptors

    from rdkitai.engine.scorecard import bbb_score, reference_pka

    scores: list[float | None] = []
    n_missing = 0
    for i in range(len(ds)):
        mol = ds.mol_at(i)
        if mol is None:
            scores.append(None)
            n_missing += 1
            continue
        try:
            mw = float(Descriptors.MolWt(mol))
            hbd = float(rdMolDescriptors.CalcNumHBD(mol))
            hba = float(rdMolDescriptors.CalcNumHBA(mol))
            tpsa = float(rdMolDescriptors.CalcTPSA(mol))
            heavy = float(mol.GetNumHeavyAtoms())
            aromatic = float(rdMolDescriptors.CalcNumAromaticRings(mol))
        except Exception:  # noqa: BLE001
            scores.append(None)
            n_missing += 1
            continue
        ratio = (hbd + hba) / (mw**0.5) if mw > 0 else None
        basic, acidic = reference_pka(mol)
        value = bbb_score(aromatic, heavy, ratio, tpsa, basic if basic is not None else acidic)
        scores.append(value)
        if value is None:
            n_missing += 1
    return _add_columns(
        ds,
        "compute_bbb_score",
        params,
        {"BBB_Score": scores},
        {"BBB_Score": "Float64"},
        {"n_missing": n_missing},
    )


# ---------------------------------------------------------------------------
# compute_cns_profile
# ---------------------------------------------------------------------------
def op_compute_cns_profile(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Combine ``CNS_MPO`` and ``BBB_Score`` into a ``CNS+``/``CNS-`` profile."""
    from rdkitai.engine.scorecard import BBB_SCORE_THRESHOLD, CNS_MPO_THRESHOLD

    missing = [c for c in ("CNS_MPO", "BBB_Score") if c not in ds.columns]
    if missing:
        raise ValueError(
            f"CNS_Profile needs column(s) {missing}; run compute_cns_mpo and "
            "compute_bbb_score first"
        )
    profiles: list[str | None] = []
    for i in range(len(ds)):
        mpo = _column_float(ds, "CNS_MPO", i)
        bbb = _column_float(ds, "BBB_Score", i)
        if mpo is None or bbb is None:
            profiles.append(None)
            continue
        favourable = mpo >= CNS_MPO_THRESHOLD and bbb >= BBB_SCORE_THRESHOLD
        profiles.append("CNS+" if favourable else "CNS-")
    return _add_columns(
        ds,
        "compute_cns_profile",
        params,
        {"CNS_Profile": profiles},
        {"CNS_Profile": "string"},
        {
            "cns_mpo_threshold": CNS_MPO_THRESHOLD,
            "bbb_threshold": BBB_SCORE_THRESHOLD,
        },
    )


# ---------------------------------------------------------------------------
# compute_chem_class
# ---------------------------------------------------------------------------
def op_compute_chem_class(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Assign ``ChemClass`` and its docking confidence weight."""
    from rdkit.Chem import Descriptors, rdMolDescriptors

    from rdkitai.engine.scorecard import chem_class, docking_weight

    classes: list[str | None] = []
    weights: list[float | None] = []
    for i in range(len(ds)):
        mol = ds.mol_at(i)
        if mol is None:
            classes.append(None)
            weights.append(None)
            continue
        try:
            label = chem_class(
                mol,
                mw=float(Descriptors.MolWt(mol)),
                logp=float(Descriptors.MolLogP(mol)),
                hbd=float(rdMolDescriptors.CalcNumHBD(mol)),
                hba=float(rdMolDescriptors.CalcNumHBA(mol)),
                tpsa=float(rdMolDescriptors.CalcTPSA(mol)),
                fsp3=float(rdMolDescriptors.CalcFractionCSP3(mol)),
                rings=float(rdMolDescriptors.CalcNumRings(mol)),
                rot_bonds=float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
                stereo_centers=float(rdMolDescriptors.CalcNumAtomStereoCenters(mol)),
                heavy_atoms=float(mol.GetNumHeavyAtoms()),
            )
        except Exception:  # noqa: BLE001
            classes.append(None)
            weights.append(None)
            continue
        classes.append(label)
        weights.append(docking_weight(label))
    return _add_columns(
        ds,
        "compute_chem_class",
        params,
        {"ChemClass": classes, "DockingWeight": weights},
        {"ChemClass": "string", "DockingWeight": "Float64"},
    )


# ---------------------------------------------------------------------------
# flag_structural_alerts
# ---------------------------------------------------------------------------
def _alert_detail(name: str, mol) -> list[str]:
    from rdkitai.engine.filters import alerts

    try:
        return list(alerts(name, mol))
    except Exception:  # noqa: BLE001 — a rule failure must not drop or hide a row
        return ["rule evaluation failed"]


def _checked_rule_sets(rule_sets: list[str]) -> list[str]:
    """Reject an unknown rule set up front, naming the ones that exist."""
    from rdkitai.engine.filters import ALERT_RULE_SETS

    unknown = sorted(set(rule_sets) - set(ALERT_RULE_SETS))
    if unknown:
        raise ValueError(
            f"unknown rule set(s) {unknown}; known: {list(ALERT_RULE_SETS)}"
        )
    return rule_sets


def op_flag_structural_alerts(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Flag alerting rule sets *without* removing any row."""
    rule_sets = _checked_rule_sets(
        list(params.get("rule_sets") or DEFAULT_ALERT_RULE_SETS)
    )
    n_before = len(ds)
    fired: list[str | None] = []
    counts: list[int | None] = []
    reasons: list[str | None] = []
    n_alerted = 0
    for i in range(n_before):
        mol = ds.mol_at(i)
        if mol is None:
            fired.append(None)
            counts.append(None)
            reasons.append(None)
            continue
        names: list[str] = []
        details: list[str] = []
        total = 0
        for rule_set in rule_sets:
            hits = _alert_detail(rule_set, mol)
            if not hits:
                continue
            names.append(rule_set)
            total += len(hits)
            details.extend(f"{rule_set}:{hit}" for hit in hits)
        fired.append(";".join(names))
        counts.append(total)
        reasons.append(";".join(details))
        if names:
            n_alerted += 1
    return _add_columns(
        ds,
        "flag_structural_alerts",
        params,
        {
            "Structural_Alerts": fired,
            "Alert_Count": counts,
            "Alert_Reasons": reasons,
        },
        {"Structural_Alerts": "string", "Alert_Count": "Int64", "Alert_Reasons": "string"},
        {"rule_sets": rule_sets, "n_alerted": n_alerted},
    )


# ---------------------------------------------------------------------------
# compute_compound_grade
# ---------------------------------------------------------------------------
def op_compute_compound_grade(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Grade every row A-D and write the reason for that grade beside it."""
    from rdkit.Chem import Descriptors, rdMolDescriptors

    from rdkitai.engine.scorecard import (
        esol_logs,
        grade_label,
        grade_penalties,
        grade_rationale,
        sa_score,
        solubility_class,
    )

    # Recompute what the user has not already computed, so the grade is
    # self-contained but never contradicts a preceding scorecard column.
    have_alerts = "Structural_Alerts" in ds.columns
    have_sa = "SA_Score" in ds.columns
    alert_sets = _checked_rule_sets(
        list(params.get("rule_sets") or DEFAULT_ALERT_RULE_SETS)
    )

    grades: list[str | None] = []
    rationales: list[str | None] = []
    for i in range(len(ds)):
        mol = ds.mol_at(i)
        if mol is None:
            grades.append(None)
            rationales.append(None)
            continue
        try:
            logp = float(Descriptors.MolLogP(mol))
            mw = float(Descriptors.MolWt(mol))
            hbd = float(rdMolDescriptors.CalcNumHBD(mol))
            hba = float(rdMolDescriptors.CalcNumHBA(mol))
            rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
            aromatic = float(rdMolDescriptors.CalcNumAromaticRings(mol))
        except Exception:  # noqa: BLE001
            grades.append(None)
            rationales.append(None)
            continue
        if have_alerts:
            alerts_text = _column_text(ds, "Structural_Alerts", i)
        else:
            names = [
                name for name in alert_sets if _alert_detail(name, mol)
            ]
            alerts_text = ";".join(names)
        sa_value = (
            _column_float(ds, "SA_Score", i) if have_sa else sa_score(mol)
        )
        solubility = solubility_class(esol_logs(logp, mw, rot, aromatic))
        lipinski_pass = mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10
        penalties = grade_penalties(
            structural_alerts=alerts_text,
            solubility=solubility,
            sa_score_value=sa_value,
        )
        letter, rationale = grade_rationale(
            penalties=penalties, logp=logp, lipinski_pass=lipinski_pass
        )
        grades.append(grade_label(letter))
        rationales.append(rationale)
    return _add_columns(
        ds,
        "compute_compound_grade",
        params,
        {"Compound_Grade": grades, "Grade_Rationale": rationales},
        {"Compound_Grade": "string", "Grade_Rationale": "string"},
        {"used_alert_column": have_alerts, "used_sa_column": have_sa},
    )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
def register() -> None:
    REGISTRY.register_many(
        [
            Op(
                name="compute_sa_score",
                schema=op_schema({}),
                handler=op_compute_sa_score,
                docstring=(
                    "Compute synthetic accessibility (Ertl) into column 'SA_Score' "
                    "(1 = easy, 10 = hard)."
                ),
                category="scorecard",
                tier="routine",
            ),
            Op(
                name="compute_cns_mpo",
                schema=op_schema(
                    {
                        "pH": param(
                            "number",
                            tier="routine",
                            default=7.4,
                            minimum=0,
                            maximum=14,
                            unit="pH",
                            group="Ionization",
                            help="pH used for the cLogD term; reuses LogD_pH<pH>.",
                        )
                    }
                ),
                handler=op_compute_cns_mpo,
                docstring=(
                    "Compute the Wager CNS-MPO desirability score (0-6) and its "
                    ">= 4 pass flag."
                ),
                category="scorecard",
                tier="routine",
            ),
            Op(
                name="compute_bbb_score",
                schema=op_schema({}),
                handler=op_compute_bbb_score,
                docstring="Compute the Gupta 2019 blood-brain-barrier score (0-6).",
                category="scorecard",
                tier="routine",
            ),
            Op(
                name="compute_cns_profile",
                schema=op_schema({}),
                handler=op_compute_cns_profile,
                docstring=(
                    "Combine CNS_MPO and BBB_Score into a 'CNS+'/'CNS-' profile "
                    "(run compute_cns_mpo and compute_bbb_score first)."
                ),
                category="scorecard",
                tier="advanced",
            ),
            Op(
                name="compute_chem_class",
                schema=op_schema({}),
                handler=op_compute_chem_class,
                docstring=(
                    "Assign ChemClass (Ro5/bRo5/PROTAC/NP_like/Other) and the "
                    "class's docking confidence weight."
                ),
                category="scorecard",
                tier="routine",
            ),
            Op(
                name="flag_structural_alerts",
                schema=op_schema(
                    {
                        "rule_sets": param(
                            "array",
                            tier="advanced",
                            items={"type": "string", "enum": _alert_rule_sets()},
                            group="Alerts",
                            help="Rule sets to flag; rows are never removed.",
                        )
                    }
                ),
                handler=op_flag_structural_alerts,
                docstring=(
                    "Flag which structural-alert rule sets fire, without removing "
                    "rows (use filter_<rule_set> to remove them)."
                ),
                category="scorecard",
                tier="advanced",
            ),
            Op(
                name="compute_compound_grade",
                schema=op_schema({}),
                handler=op_compute_compound_grade,
                docstring=(
                    "Grade every molecule A-D from structural alerts, ESOL "
                    "solubility, SA_Score and Lipinski, with a written rationale."
                ),
                category="scorecard",
                tier="routine",
            ),
        ]
    )
