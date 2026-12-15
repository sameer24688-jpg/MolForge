"""Tests for the schema-driven operation catalog (``engine/catalog.py``).

The catalog is what lets the workbench expose *every* registered operation
generically. These tests pin its contract: complete coverage of the registry,
correct widget kinds for every schema shape in use, and parameter building that
fails closed exactly like the engine's own schema validation.
"""

from __future__ import annotations

import pytest

from rdkitai.engine import REGISTRY, catalog
from rdkitai.engine.catalog import (
    KIND_ANY,
    KIND_BOOL,
    KIND_ENUM,
    KIND_FLOAT,
    KIND_FLOAT_LIST,
    KIND_INT,
    KIND_PATH,
    KIND_STR,
    KIND_STR_LIST,
    build_params,
    op_available,
    op_params,
    op_summary,
    ops_by_category,
    parse_param_value,
)

KINDS = {
    KIND_BOOL,
    KIND_INT,
    KIND_FLOAT,
    KIND_STR,
    KIND_ENUM,
    KIND_STR_LIST,
    KIND_FLOAT_LIST,
    KIND_PATH,
    KIND_ANY,
}


def test_basic_and_advanced_partition_the_registry():
    basic = set(catalog.basic_ops())
    advanced = set(catalog.advanced_ops())
    assert basic | advanced == set(REGISTRY.names())
    assert basic & advanced == set()
    assert len(catalog.basic_ops()) == len(REGISTRY.routine_names())
    assert len(catalog.advanced_ops()) == len(REGISTRY.advanced_names())


def test_ops_by_category_covers_every_op_once():
    by_cat = ops_by_category()
    flat = [name for names in by_cat.values() for name in names]
    assert sorted(flat) == REGISTRY.names()
    assert len(flat) == len(set(flat))


@pytest.mark.parametrize("name", REGISTRY.names())
def test_op_params_are_wellformed(name):
    op = REGISTRY.get(name)
    for spec in op_params(op):
        assert spec.kind in KINDS
        assert spec.tier in ("routine", "advanced")
        if spec.kind == KIND_ENUM:
            assert spec.enum
            if spec.has_default:
                assert spec.default in spec.enum


def test_widget_kinds_for_representative_shapes():
    cluster = {s.name: s.kind for s in op_params(REGISTRY.get("cluster_butina"))}
    assert cluster["family"] == KIND_ENUM
    assert cluster["radius"] == KIND_INT
    assert cluster["count"] == KIND_BOOL

    logd = {s.name: s.kind for s in op_params(REGISTRY.get("compute_logd"))}
    assert logd["pH"] == KIND_FLOAT_LIST  # number OR array of number
    assert logd["pka_source"] == KIND_ENUM

    sort = {s.name: s.kind for s in op_params(REGISTRY.get("sort"))}
    assert sort["columns"] == KIND_STR_LIST  # string OR array of string

    strip = {s.name: s.kind for s in op_params(REGISTRY.get("strip_salts"))}
    assert strip["salt_list"] == KIND_STR_LIST

    add = {s.name: s.kind for s in op_params(REGISTRY.get("add_constant_column"))}
    assert add["value"] == KIND_ANY

    dock = {s.name: s.kind for s in op_params(REGISTRY.get("import_docking_scores"))}
    assert dock["path"] == KIND_PATH


def test_only_merge_datasets_is_unrunnable_from_the_workbench():
    unavailable = [n for n in REGISTRY.names() if not op_available(REGISTRY.get(n))[0]]
    assert unavailable == ["merge_datasets"]
    ok, reason = op_available(REGISTRY.get("merge_datasets"))
    assert ok is False
    assert "external dataset" in reason


def test_parse_param_value_lists_and_scalars():
    specs = {s.name: s for s in op_params(REGISTRY.get("compute_logd"))}
    assert parse_param_value(specs["pH"], "7.4, 5.0") == [7.4, 5.0]
    assert parse_param_value(specs["pH"], [7.4]) == [7.4]
    assert parse_param_value(specs["max_ionizable_sites"], "3") == 3


def test_build_params_fills_defaults_and_validates():
    op = REGISTRY.get("sort")
    params = build_params(op, {"columns": "MW, LogP"})
    assert params["columns"] == ["MW", "LogP"]
    assert params["ascending"] is True
    op.validate_params(params)


def test_build_params_raises_on_missing_required():
    op = REGISTRY.get("filter_text")
    with pytest.raises(ValueError, match="required"):
        build_params(op, {"column": "Name"})


def test_defaults_alone_validate_for_every_runnable_op():
    for name in REGISTRY.names():
        op = REGISTRY.get(name)
        specs = op_params(op)
        if any(spec.required and not spec.has_default for spec in specs):
            continue  # needs user input; covered by the required-param test
        params = build_params(op, {})
        op.validate_params(params)  # must not raise


def test_op_summary_reports_availability():
    summary = op_summary("merge_datasets")
    assert summary["available"] is False
    assert summary["reason"]
    assert op_summary("compute_sa_score")["available"] is True
