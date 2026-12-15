"""Standardization operations.

Every operation is a pure per-molecule transform. Failures are recorded in
the Dataset history (``n_failed``) and the original molecule is left in
place — a standardization failure never drops or corrupts a record silently.
"""

from __future__ import annotations

from typing import Any

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import REGISTRY, Op, op_schema, param, param_any

_EMPTY_SCHEMA: dict[str, Any] = op_schema({})


def _canonical(mol, remove_hs: bool = True):
    from rdkit import Chem

    if mol is None:
        return None
    m = Chem.Mol(mol)
    if remove_hs:
        m = Chem.RemoveHs(m)
    smi = Chem.MolToSmiles(m, canonical=True)
    return smi, m


# ---------------------------------------------------------------------------
# Per-molecule transforms (pure)
# ---------------------------------------------------------------------------
def _sanitize(mol):
    from rdkit import Chem

    if mol is None:
        return None
    m = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(m)
        smi = Chem.MolToSmiles(m, canonical=True)
        return smi, m
    except Exception:
        return None


def _neutralize(mol):
    from rdkit import Chem

    if mol is None:
        return None
    m = Chem.Mol(mol)
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        neutral = rdMolStandardize.Uncharger().uncharge(m)
        return Chem.MolToSmiles(neutral, canonical=True), neutral
    except Exception:
        return None


def _tautomer(mol):
    from rdkit import Chem

    if mol is None:
        return None
    m = Chem.Mol(mol)
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        enumerator = rdMolStandardize.TautomerEnumerator()
        canon = enumerator.Canonicalize(m)
        return Chem.MolToSmiles(canon, canonical=True), canon
    except Exception:
        return None


def _strip_stereo(mol):
    from rdkit import Chem

    if mol is None:
        return None
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m, canonical=True), m


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------
def op_sanitize(ds: Dataset, params: dict[str, Any]) -> Dataset:
    return ds.transform_molecules(_sanitize, "sanitize")


def _summarize_salts(
    reports: list[dict[str, Any]], n_failed: int
) -> dict[str, Any]:
    return {
        "n_salt_removed": sum(
            1 for r in reports if r.get("removed_count", 0) > 0
        ),
        "n_mixture": sum(1 for r in reports if "mixture:" in (r.get("flag") or "")),
        "n_inorganic": sum(
            1 for r in reports if (r.get("flag") or "") == "inorganic_only"
        ),
    }


def op_strip_salts(ds: Dataset, params: dict[str, Any]) -> Dataset:
    from rdkitai.engine.standardize import standardize

    resolved = {
        "remove_counterions": params.get("remove_counterions", True),
        "neutralize": params.get("neutralize", True),
        "prefer_organic": params.get("prefer_organic", True),
        "salt_list": params.get("salt_list") or [],
        "min_fragment_heavy_atoms": params.get("min_fragment_heavy_atoms", 6),
        "keep_salts": params.get("keep_salts", False),
        "disconnect_organometallics": params.get("disconnect_organometallics", False),
    }

    def func(mol):
        result = standardize(mol, **resolved)
        if result.failed:
            return None, None, {"flag": result.flag, "removed": [], "removed_count": 0}
        return (
            result.smiles,
            result.mol,
            {
                "flag": result.flag,
                "removed": result.removed_fragments,
                "removed_count": result.removed_count,
            },
        )

    return ds.transform_with_report(
        func,
        "strip_salts",
        flag_col="_rdkitai_salt_flag",
        summarize=_summarize_salts,
        **resolved,
    )


def op_neutralize(ds: Dataset, params: dict[str, Any]) -> Dataset:
    return ds.transform_molecules(_neutralize, "neutralize")


def op_tautomer(ds: Dataset, params: dict[str, Any]) -> Dataset:
    return ds.transform_molecules(_tautomer, "canonical_tautomer")


def op_strip_stereo(ds: Dataset, params: dict[str, Any]) -> Dataset:
    return ds.transform_molecules(_strip_stereo, "strip_stereo")


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
def register() -> None:
    REGISTRY.register_many(
        [
            Op(
                name="sanitize",
                schema=_EMPTY_SCHEMA,
                handler=op_sanitize,
                docstring="Sanitize and canonicalize every molecule (no 3D generation).",
                category="standardize",
                tier="routine",
            ),
            Op(
                name="strip_salts",
                schema=op_schema(
                    {
                        "remove_counterions": param(
                            "boolean",
                            tier="routine",
                            default=True,
                            group="Salts",
                            help="Remove counterions with SaltRemover.",
                        ),
                        "neutralize": param(
                            "boolean",
                            tier="routine",
                            default=True,
                            group="Charges",
                            help="Neutralize formal charges (Uncharger).",
                        ),
                        "prefer_organic": param(
                            "boolean",
                            tier="advanced",
                            default=True,
                            group="Salts",
                            help="Prefer the organic fragment when choosing the parent.",
                        ),
                        "salt_list": param_any(
                            [{"type": "array", "items": {"type": "string"}}],
                            tier="advanced",
                            default=[],
                            group="Salts",
                            help="Explicit salt fragments; UI only, never from an AI plan.",
                        ),
                        "min_fragment_heavy_atoms": param(
                            "integer",
                            tier="advanced",
                            default=6,
                            minimum=1,
                            maximum=1000,
                            unit="atoms",
                            group="Salts",
                            help="Minimum heavy atoms for a fragment to count as organic.",
                        ),
                        "keep_salts": param(
                            "boolean",
                            tier="advanced",
                            default=False,
                            group="Salts",
                            help="Keep the salt rather than stripping it.",
                        ),
                        "disconnect_organometallics": param(
                            "boolean",
                            tier="advanced",
                            default=False,
                            group="Salts",
                            help="Disconnect metal-organic bonds before stripping.",
                        ),
                    }
                ),
                handler=op_strip_salts,
                docstring=(
                    "Remove counterions and neutralize charges per molecule, keeping "
                    "the preferred organic parent. Mixtures are flagged, never "
                    "silently collapsed; removed fragments are recorded."
                ),
                category="standardize",
                tier="routine",
            ),
            Op(
                name="neutralize",
                schema=_EMPTY_SCHEMA,
                handler=op_neutralize,
                docstring="Neutralize formal charges on every molecule (Uncharger).",
                category="standardize",
                tier="routine",
            ),
            Op(
                name="canonical_tautomer",
                schema=_EMPTY_SCHEMA,
                handler=op_tautomer,
                docstring="Generate the canonical tautomer for every molecule.",
                category="standardize",
                tier="advanced",
            ),
            Op(
                name="strip_stereo",
                schema=_EMPTY_SCHEMA,
                handler=op_strip_stereo,
                docstring="Remove stereochemistry information from every molecule.",
                category="standardize",
                tier="advanced",
            ),
        ]
    )
