"""Descriptor operations.

Each op computes one descriptor column (or the shared Convertia property set)
and appends it to the Dataset. Values are RDKit-computed floats/strings; a
molecule that cannot be evaluated contributes ``None`` and is counted in the
history entry as ``n_missing``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.packs import CORE_DESCRIPTORS
from rdkitai.engine.registry import REGISTRY, Op, op_schema, param, param_any

_ROUTINE_DESCRIPTORS = frozenset(CORE_DESCRIPTORS)


def _apply_descriptor(smiles_chunk: list, func: Callable[[Any], Any]) -> list:
    """Worker: parse one chunk of SMILES and apply a descriptor function."""
    from rdkitai.engine.molecules import mol_from_smiles

    return [func(mol_from_smiles(s)) for s in smiles_chunk]


def _desc_values(ds: Dataset, func: Callable[[Any], Any]) -> list:
    """Compute descriptor values chunk-by-chunk (P2.3).

    SMILES, not Mols, cross the process boundary; ``n_jobs`` and ``chunk_size``
    come from the application config so ``n_jobs=1`` and ``n_jobs=N`` produce
    identical, ordered results.
    """
    from functools import partial

    from rdkitai.core.config import get_config
    from rdkitai.engine.executor import map_chunks

    cfg = get_config()
    return map_chunks(
        ds.smiles_list(),
        partial(_apply_descriptor, func=func),
        chunk_size=cfg.chunk_size,
        n_jobs=cfg.n_jobs,
    )


def _missing_failures(ds: Dataset, raw: list, op: str):
    """Classify None descriptor values as parse or descriptor failures (P2.6)."""
    from rdkitai.engine.transaction import FailureCollector

    collector = FailureCollector(op)
    smiles = ds.smiles_list()
    for i, value in enumerate(raw):
        if value is not None:
            continue
        stage = "parse" if ds.mol_at(i) is None else "descriptor"
        reason = "unparseable SMILES" if stage == "parse" else "descriptor returned no value"
        collector.add(ds.row_ids[i], smiles[i] if i < len(smiles) else "", stage, reason)
    return collector


def _numeric_handler(column: str, func: Callable[[Any], float | None], name: str):
    def handler(ds: Dataset, params: dict[str, Any]) -> Dataset:
        import pandas as pd

        from rdkitai.engine.dataset import Operation

        raw = _desc_values(ds, func)
        failures = _missing_failures(ds, raw, name)
        n_missing = failures.n_total
        values = pd.array(raw, dtype="Float64")
        n_before = len(ds)
        ds.add_column(
            column,
            values,
            record=False,
            derived_op=name,
            derived_params=dict(params),
        )
        detail: dict[str, Any] = {"column": column, "n_missing": n_missing}
        if failures.n_total:
            detail.update(failures.summary())
        ds._history.append(Operation(name, detail, n_before, len(ds)))
        return ds

    handler.__name__ = name
    return handler


def _schema(description: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
        "description": description,
    }


# ---------------------------------------------------------------------------
# Per-molecule descriptor functions (pure, never raise)
# ---------------------------------------------------------------------------
def _safe(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except Exception:
        return None


def _mw(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.MolWt(m)) if m is not None else None


def _logp(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.MolLogP(m)) if m is not None else None


def _tpsa(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcTPSA(m)) if m is not None else None


def _hbd(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumHBD(m)) if m is not None else None


def _hba(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumHBA(m)) if m is not None else None


def _rot_bonds(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumRotatableBonds(m)) if m is not None else None


def _heavy_atoms(m):
    return _safe(lambda: m.GetNumHeavyAtoms()) if m is not None else None


def _stereo_centers(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumAtomStereoCenters(m)) if m is not None else None


def _qed(m):
    from rdkit.Chem import QED

    return _safe(lambda: QED.qed(m)) if m is not None else None


def _fsp3(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcFractionCSP3(m)) if m is not None else None


def _ring_count(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumRings(m)) if m is not None else None


def _aromatic_rings(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumAromaticRings(m)) if m is not None else None


def _aliphatic_rings(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumAliphaticRings(m)) if m is not None else None


def _heteroatoms(m):
    if m is None:
        return None
    return _safe(lambda: sum(1 for a in m.GetAtoms() if a.GetAtomicNum() not in (1, 6)))


def _saturated_rings(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumSaturatedRings(m)) if m is not None else None


def _num_atoms(m):
    return _safe(lambda: m.GetNumAtoms()) if m is not None else None


def _num_bonds(m):
    return _safe(lambda: m.GetNumBonds()) if m is not None else None


def _exact_mw(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.ExactMolWt(m)) if m is not None else None


def _formal_charge(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcFormalCharge(m)) if m is not None else None


def _amw(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.MolMR(m)) if m is not None else None


def _n_lipinski_hba(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumLipinskiHBA(m)) if m is not None else None


def _n_lipinski_hbd(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumLipinskiHBD(m)) if m is not None else None


def _n_amide_bonds(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumAmideBonds(m)) if m is not None else None


def _n_bridgehead_atoms(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumBridgeheadAtoms(m)) if m is not None else None


def _n_spiro_atoms(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumSpiroAtoms(m)) if m is not None else None


def _n_heterocycles(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumHeterocycles(m)) if m is not None else None


def _slogp(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.MolLogP(m)) if m is not None else None


def _balabanj(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.BalabanJ(m)) if m is not None else None


def _bertzct(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.BertzCT(m)) if m is not None else None


def _chi0v(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.Chi0v(m)) if m is not None else None


def _kappa1(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.Kappa1(m)) if m is not None else None


def _radical_electrons(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.NumRadicalElectrons(m)) if m is not None else None


def _valence_electrons(m):
    from rdkit.Chem import Descriptors

    return _safe(lambda: Descriptors.NumValenceElectrons(m)) if m is not None else None


def _heteroatom_neighbors(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcNumHeteroatomNeighbors(m)) if m is not None else None


def _formula(m):
    from rdkit.Chem import rdMolDescriptors

    return _safe(lambda: rdMolDescriptors.CalcMolFormula(m)) if m is not None else None


def _canonical_smiles(m):
    from rdkit import Chem

    return _safe(lambda: Chem.MolToSmiles(m, canonical=True)) if m is not None else None


def _inchikey(m):
    from rdkit.Chem import inchi

    return _safe(lambda: inchi.MolToInchiKey(m)) if m is not None else None


def _murcko(m):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    if m is None:
        return None
    # Acyclic molecules have an empty Murcko scaffold: record "" (P1.4),
    # never None — an empty scaffold is a valid, expected result.
    return _safe(lambda: Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))) or ""


# ---------------------------------------------------------------------------
# Column-style handler (strings/None) for non-numeric descriptors
# ---------------------------------------------------------------------------
def _column_handler(column: str, func: Callable[[Any], Any], name: str):
    def handler(ds: Dataset, params: dict[str, Any]) -> Dataset:
        import pandas as pd

        from rdkitai.engine.dataset import Operation

        raw = _desc_values(ds, func)
        failures = _missing_failures(ds, raw, name)
        n_missing = failures.n_total
        values = pd.array(raw, dtype="string")
        n_before = len(ds)
        ds.add_column(
            column,
            values,
            record=False,
            derived_op=name,
            derived_params=dict(params),
        )
        detail: dict[str, Any] = {"column": column, "n_missing": n_missing}
        if failures.n_total:
            detail.update(failures.summary())
        ds._history.append(Operation(name, detail, n_before, len(ds)))
        return ds

    handler.__name__ = name
    return handler


_DESCRIPTORS: list[tuple[str, str, Callable[[Any], Any]]] = [
    ("MW", "Molecular weight (g/mol)", _mw),
    ("LogP", "Wildman-Crippen octanol/water partition coefficient", _logp),
    ("TPSA", "Topological polar surface area (Å²)", _tpsa),
    ("HBD", "Number of hydrogen bond donors", _hbd),
    ("HBA", "Number of hydrogen bond acceptors", _hba),
    ("RotatableBonds", "Number of rotatable bonds", _rot_bonds),
    ("HeavyAtoms", "Number of heavy atoms", _heavy_atoms),
    ("StereoCenters", "Number of atom stereo centers", _stereo_centers),
    ("QED", "Quantitative estimate of drug-likeness (0-1)", _qed),
    ("Fsp3", "Fraction of sp3-hybridized carbons", _fsp3),
    ("RingCount", "Number of rings", _ring_count),
    ("AromaticRings", "Number of aromatic rings", _aromatic_rings),
    ("AliphaticRings", "Number of aliphatic rings", _aliphatic_rings),
    ("Heteroatoms", "Number of heteroatoms (non-C, non-H)", _heteroatoms),
    ("SaturatedRings", "Number of saturated rings", _saturated_rings),
    ("NumAtoms", "Number of atoms (including H)", _num_atoms),
    ("NumBonds", "Number of bonds", _num_bonds),
    ("ExactMW", "Exact molecular weight (monoisotopic)", _exact_mw),
    ("FormalCharge", "Total formal charge", _formal_charge),
    ("MolarRefractivity", "Molar refractivity", _amw),
    ("LipinskiHBA", "Lipinski H-bond acceptors (N+O count)", _n_lipinski_hba),
    ("LipinskiHBD", "Lipinski H-bond donors (NH+OH count)", _n_lipinski_hbd),
    ("AmideBonds", "Number of amide bonds", _n_amide_bonds),
    ("BridgeheadAtoms", "Number of bridgehead atoms", _n_bridgehead_atoms),
    ("SpiroAtoms", "Number of spiro atoms", _n_spiro_atoms),
    ("Heterocycles", "Number of heterocycles", _n_heterocycles),
    ("BalabanJ", "Balaban J topological index", _balabanj),
    ("BertzCT", "Bertz complexity index", _bertzct),
    ("Chi0v", "Hall-Kier Chi0v connectivity index", _chi0v),
    ("Kappa1", "Hall-Kier kappa1 shape index", _kappa1),
    ("NumRadicalElectrons", "Number of radical electrons", _radical_electrons),
    ("NumValenceElectrons", "Number of valence electrons", _valence_electrons),
    ("NumHeteroatomNeighbors", "Number of heteroatom neighbors", _heteroatom_neighbors),
]

_COLUMN_DESCRIPTORS: list[tuple[str, str, Callable[[Any], Any]]] = [
    ("Formula", "Molecular formula", _formula),
    ("CanonicalSMILES", "Canonical SMILES", _canonical_smiles),
    ("InChIKey", "InChIKey identifier", _inchikey),
    ("MurckoScaffold", "Murcko scaffold SMILES", _murcko),
]


# The shared property set, in a fixed column order. Column names are kept for
# legacy compatibility with the former Convertia-backed implementation; values
# are now native RDKit descriptors with numeric dtypes (P0.2).
#: Output columns. The SMILES column is deliberately absent: it is the source of
#: truth (D5), so a descriptor pass must never rewrite it. Writing a canonical
#: SMILES over it used to blank unparseable rows and break derived-column
#: digests. Canonical SMILES is available from ``compute_canonicalsmiles``.
_PROPERTY_COLUMNS: tuple[str, ...] = (
    "MolecularWeight",
    "Formula",
    "CLogP",
    "TPSA",
    "NumHAcceptors",
    "NumHDonors",
    "NumRotatableBonds",
    "NumHeavyAtoms",
    "NumStereoCenters",
)

_STRING_PROPERTY_COLUMNS = frozenset({"Formula"})


def _compute_properties_row(mol) -> dict[str, Any]:
    """Compute the shared property set for one Mol. Raises on failure."""
    from rdkit.Chem import Descriptors, rdMolDescriptors

    return {
        "MolecularWeight": float(Descriptors.MolWt(mol)),
        "Formula": rdMolDescriptors.CalcMolFormula(mol),
        "CLogP": float(Descriptors.MolLogP(mol)),
        "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        "NumHAcceptors": int(rdMolDescriptors.CalcNumHBA(mol)),
        "NumHDonors": int(rdMolDescriptors.CalcNumHBD(mol)),
        "NumRotatableBonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "NumHeavyAtoms": int(mol.GetNumHeavyAtoms()),
        "NumStereoCenters": int(rdMolDescriptors.CalcNumAtomStereoCenters(mol)),
    }


def op_compute_all(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Compute the shared property set on every molecule (native RDKit)."""
    from rdkitai.engine.dataset import Operation  # isort: skip
    from rdkitai.engine.transaction import FailureCollector

    rows: list[dict[str, Any] | None] = []
    failures = FailureCollector("compute_properties")
    smiles = ds.smiles_list()
    for i in range(len(ds)):
        mol = ds.mol_at(i)
        row: dict[str, Any] | None = None
        if mol is not None:
            try:
                row = _compute_properties_row(mol)
            except Exception:  # noqa: BLE001 — a failed row is recorded, never guessed
                row = None
        if row is None:
            stage = "parse" if mol is None else "descriptor"
            reason = (
                "unparseable SMILES"
                if stage == "parse"
                else "property set could not be computed"
            )
            failures.add(ds.row_ids[i], smiles[i] if i < len(smiles) else "", stage, reason)
        rows.append(row)

    n_before = len(ds)
    for key in _PROPERTY_COLUMNS:
        if key in _STRING_PROPERTY_COLUMNS:
            col = [r.get(key) if r is not None else None for r in rows]
        else:
            col = [
                float(r[key]) if r is not None and r.get(key) is not None else float("nan")
                for r in rows
            ]
        ds.add_column(
            key,
            col,
            record=False,
            derived_op="compute_properties",
            derived_params=dict(params),
        )
    detail: dict[str, Any] = {
        "columns": list(_PROPERTY_COLUMNS),
        "n_missing": failures.n_total,
    }
    if failures.n_total:
        detail.update(failures.summary())
    ds._history.append(Operation("compute_properties", detail, n_before, len(ds)))
    return ds


def _merge_flag(current: str, new: str) -> str:
    """Combine two ``;``-separated flag strings without duplicates."""
    if not new:
        return current
    parts = [p for p in current.split(";") if p]
    if new not in parts:
        parts.append(new)
    return ";".join(parts)


def _fragments(mol) -> list:
    from rdkit import Chem

    return list(Chem.GetMolFrags(mol, asMols=False))


def op_compute_logd(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Compute logD(pH) columns from rule- or column-derived pKa values."""
    import pandas as pd

    from rdkitai.engine.dataset import Operation
    from rdkitai.engine.logd import compute_logd, logp_neutral
    from rdkitai.engine.transaction import FailureCollector

    ph_values = params.get("pH", [7.4])
    if isinstance(ph_values, (int, float)):
        ph_values = [ph_values]
    pka_source = params.get("pka_source", "rules")
    pka_column = params.get("pka_column")
    penalty = params.get("ion_logp_penalty")
    max_sites = params.get("max_ionizable_sites", 4)

    n_before = len(ds)
    # Per-row flags are accumulated across ALL requested pH values: the flag
    # column describes the row, so a later pH must not silently overwrite an
    # earlier pH's warning (previously only the last pH's flags survived).
    row_flags: list[str] = [""] * n_before
    columns: dict[str, list[float | None]] = {}
    for ph in ph_values:
        values: list[float | None] = []
        for i in range(n_before):
            mol = ds.mol_at(i)
            if mol is None:
                values.append(None)
                row_flags[i] = _merge_flag(row_flags[i], "unparseable")
                continue
            if pka_source == "none":
                values.append(logp_neutral(mol))
                continue
            pka_value = None
            if pka_source == "column" and pka_column and pka_column in ds.df.columns:
                try:
                    pka_value = float(ds.df[pka_column].iloc[i])
                except (ValueError, TypeError):
                    pka_value = None
            value, flag = compute_logd(
                mol,
                float(ph),
                pka_value=pka_value,
                ion_logp_penalty=penalty,
                max_ionizable_sites=max_sites,
            )
            values.append(value)
            row_flags[i] = _merge_flag(row_flags[i], flag)
        columns[f"LogD_pH{ph:g}"] = values

    # Mixtures: a multi-component input has no single logD. Computing one from
    # the whole molecule silently mixes the components' logP (defect found in
    # review). Flag every mixture; the value is still reported, flagged.
    for i in range(n_before):
        mol = ds.mol_at(i)
        if mol is not None and len(_fragments(mol)) > 1:
            row_flags[i] = _merge_flag(row_flags[i], "mixture")

    op_params = {
        "pH": list(ph_values),
        "pka_source": pka_source,
        "pka_column": pka_column,
        "ion_logp_penalty": penalty,
        "max_ionizable_sites": max_sites,
    }
    failures = FailureCollector("compute_logd")
    smiles = ds.smiles_list()
    failure_flags = {"unparseable", "permanent_charge", "too_many_sites", "missing_pka"}
    for i, flag in enumerate(row_flags):
        tokens = [token for token in flag.split(";") if token in failure_flags]
        if not tokens:
            continue  # "mixture" and "zwitterion_dominant" are warnings, not failures
        stage = "parse" if "unparseable" in tokens else "logd"
        failures.add(
            ds.row_ids[i],
            smiles[i] if i < len(smiles) else "",
            stage,
            ";".join(tokens),
        )

    for col_name, values in columns.items():
        ds.add_column(
            col_name,
            pd.array(values, dtype="Float64"),
            record=False,
            derived_op="compute_logd",
            derived_params=op_params,
        )
    ds.add_column(
        "_rdkitai_flag",
        pd.array(row_flags, dtype="string"),
        record=False,
        derived_op="compute_logd",
        derived_params=op_params,
    )
    ds.add_column(
        "_rdkitai_pka_source",
        pd.array([pka_source] * n_before, dtype="string"),
        record=False,
        derived_op="compute_logd",
        derived_params=op_params,
    )
    detail = dict(op_params)
    if failures.n_total:
        detail.update(failures.summary())
    ds._history.append(Operation("compute_logd", detail, n_before, len(ds)))
    return ds


def register() -> None:
    ops: list[Op] = []
    for column, desc, func in _DESCRIPTORS:
        name = f"compute_{column.lower()}"
        handler = _numeric_handler(column, func, name)
        ops.append(
            Op(
                name=name,
                schema=_schema(f"Compute {desc} for every molecule into column '{column}'."),
                handler=handler,
                docstring=f"Compute {desc}.",
                category="descriptors",
                tier="routine" if name in _ROUTINE_DESCRIPTORS else "advanced",
            )
        )
    for column, desc, func in _COLUMN_DESCRIPTORS:
        name = f"compute_{column.lower()}"
        handler = _column_handler(column, func, name)
        ops.append(
            Op(
                name=name,
                schema=_schema(f"Compute {desc} for every molecule into column '{column}'."),
                handler=handler,
                docstring=f"Compute {desc}.",
                category="descriptors",
                tier="routine" if name in _ROUTINE_DESCRIPTORS else "advanced",
            )
        )
    ops.append(
        Op(
            name="compute_properties",
            schema=_schema(
                "Compute the shared property set (SMILES, MolecularWeight, Formula, "
                "CLogP, TPSA, HBA, HBD, RotatableBonds, HeavyAtoms, StereoCenters)."
            ),
            handler=op_compute_all,
            docstring="Compute the standard shared property set for every molecule.",
            category="descriptors",
            tier="advanced",
        )
    )
    ops.append(
        Op(
            name="compute_crippen_logp",
            schema=_schema("Compute the Wildman-Crippen logP into column 'CrippenLogP'."),
            handler=_numeric_handler("CrippenLogP", _slogp, "compute_crippen_logp"),
            docstring="Compute Wildman-Crippen logP (identical to LogP by definition).",
            category="descriptors",
            tier="routine",
        )
    )
    ops.append(
        Op(
            name="compute_slogp",
            schema=_schema("Compute Wildman-Crippen logP into column 'SlogP' (deprecated)."),
            handler=_numeric_handler("SlogP", _slogp, "compute_slogp"),
            docstring=(
                "Deprecated alias of compute_crippen_logp — equals LogP by definition."
            ),
            category="descriptors",
            tier="advanced",
        )
    )
    ops.append(
        Op(
            name="compute_logd",
            schema=op_schema(
                {
                    "pH": param_any(
                        [
                            {"type": "number", "minimum": 0, "maximum": 14},
                            {
                                "type": "array",
                                "items": {"type": "number", "minimum": 0, "maximum": 14},
                            },
                        ],
                        tier="routine",
                        default=[7.4],
                        unit="pH",
                        group="Ionization",
                        help="One column per pH value (LogD_pH<pH>).",
                    ),
                    "pka_source": param(
                        "string",
                        tier="advanced",
                        default="rules",
                        enum=["rules", "column", "none"],
                        group="Ionization",
                        help="Rule table, a user pKa column, or neutral logP only.",
                    ),
                    "pka_column": param(
                        "string",
                        tier="advanced",
                        group="Ionization",
                        help="Column holding per-row pKa values (pka_source=column).",
                    ),
                    "ion_logp_penalty": param(
                        "number",
                        tier="advanced",
                        minimum=0,
                        maximum=10,
                        group="Ionization",
                        help="Empirical logP penalty per ionized site; unset = neutral-only.",
                    ),
                    "max_ionizable_sites": param(
                        "integer",
                        tier="advanced",
                        default=4,
                        minimum=1,
                        maximum=16,
                        group="Ionization",
                        help="Above this many sites the row is flagged, not guessed.",
                    ),
                }
            ),
            handler=op_compute_logd,
            docstring=(
                "Compute logD at one or more pH values from rule- or column-derived "
                "pKa (triage estimate, never regulatory-grade)."
            ),
            category="descriptors",
            tier="routine",
        )
    )
    REGISTRY.register_many(ops)
