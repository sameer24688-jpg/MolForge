"""P3.1 — registry metadata contract.

``OpRegistry.validate_schemas()`` is the single gate: every registered op must
declare a tier and an output kind, every parameter must carry ``x-rdkitai``
metadata, numeric parameters must be bounded, routine ops may expose at most
four routine parameters, and derived columns must use the reserved prefix.
"""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY, packs
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import (
    META_KEY,
    OUTPUT_KINDS,
    RESERVED_COLUMN_PREFIX,
    TIERS,
    numeric_bounds,
)

#: The tier map from plan §7.1, extended by the scorecard and docking bundles.
EXPECTED_ROUTINE = {
    "sanitize",
    "strip_salts",
    "neutralize",
    "filter_valid",
    "dedupe",
    "sort",
    "compute_fingerprint",
    "compute_logd",
    "filter_lipinski",
    "filter_veber",
    "filter_pains",
    "summarize_scaffold_series",
    "diversity_pick",
    "compute_crippen_logp",
    # scorecard: cheap, no parameters, safe to run one-click
    "compute_sa_score",
    "compute_cns_mpo",
    "compute_bbb_score",
    "compute_chem_class",
    "compute_compound_grade",
    # docking readiness is a report, not an action
    "assess_docking_readiness",
    *packs.CORE_DESCRIPTORS,
}


def test_registry_contract_is_clean():
    assert REGISTRY.validate_schemas() == []


def test_registry_has_exactly_95_ops():
    # 92 ops before G4.2 + filter_category / filter_text / filter_keys.
    assert len(REGISTRY.names()) == 95


def test_every_op_declares_tier_and_output():
    for name in REGISTRY.names():
        op = REGISTRY.get(name)
        assert op.tier in TIERS, name
        assert op.output in OUTPUT_KINDS, name


def test_routine_set_matches_the_tier_map():
    assert set(REGISTRY.routine_names()) == EXPECTED_ROUTINE


def test_artifact_ops_write_to_a_sidecar_not_the_frame():
    assert REGISTRY.get("compute_fingerprint").output == "sidecar"
    assert REGISTRY.get("similarity_matrix").output == "sidecar"


def test_row_producing_ops_produce_a_new_dataset():
    op = REGISTRY.get("rgroup_decompose")
    assert op.row_producing is True
    assert op.output == "new_dataset"
    assert op.tier == "advanced"


def test_parameter_metadata_shape():
    for name in REGISTRY.names():
        op = REGISTRY.get(name)
        for prop_name, prop in op.schema.get("properties", {}).items():
            meta = prop.get(META_KEY)
            assert isinstance(meta, dict), f"{name}.{prop_name} has no {META_KEY}"
            assert meta.get("tier") in TIERS, f"{name}.{prop_name}"
            assert set(meta) <= {
                "tier",
                "default",
                "unit",
                "help",
                "group",
            }, f"{name}.{prop_name}: unexpected metadata keys {sorted(meta)}"


def test_numeric_parameters_are_bounded():
    for name in REGISTRY.names():
        op = REGISTRY.get(name)
        for prop_name, prop in op.schema.get("properties", {}).items():
            if prop.get("type") not in ("number", "integer") and "anyOf" not in prop:
                continue
            if prop.get("type") not in ("number", "integer") and not any(
                branch.get("type") in ("number", "integer")
                for branch in prop.get("anyOf", [])
                if isinstance(branch, dict)
            ):
                continue
            lo, hi = numeric_bounds(prop)
            assert lo is not None and hi is not None, f"{name}.{prop_name} lacks bounds"


def test_routine_ops_expose_at_most_four_routine_params():
    for name in REGISTRY.routine_names():
        op = REGISTRY.get(name)
        routine = [
            prop
            for prop in op.schema.get("properties", {})
            if op.param_meta(prop).get("tier") == "routine"
        ]
        assert len(routine) <= 4, f"{name} exposes {routine}"


def test_derived_column_defaults_use_the_reserved_prefix():
    for name in REGISTRY.names():
        op = REGISTRY.get(name)
        for prop_name, prop in op.schema.get("properties", {}).items():
            if prop_name != "column":
                continue
            default = prop.get(META_KEY, {}).get("default")
            if isinstance(default, str) and default.startswith("_"):
                assert default.startswith(RESERVED_COLUMN_PREFIX), f"{name}.{prop_name}"


def test_standardization_diagnostics_use_the_reserved_prefix():
    ds = Dataset(pd.DataFrame({"SMILES": ["[Na+].[O-]c1ccccc1"]}))
    REGISTRY.execute("strip_salts", ds, {})
    derived = [column for column in ds.df.columns if column.startswith("_")]
    assert "_rdkitai_salt_flag" in derived
    assert "_rdkitai_removed_fragments" in derived
    assert all(column.startswith(RESERVED_COLUMN_PREFIX) for column in derived)


def test_routine_required_parameters_are_prefilled():
    """A one-click op must not demand a parameter the user cannot see."""
    for name in REGISTRY.routine_names():
        op = REGISTRY.get(name)
        for required in op.schema.get("required", []):
            assert "default" in op.param_meta(required), f"{name}.{required}"


def test_unknown_tier_is_rejected_by_the_builder():
    from rdkitai.engine.registry import param

    with pytest.raises(ValueError):
        param("string", tier="sometimes")
