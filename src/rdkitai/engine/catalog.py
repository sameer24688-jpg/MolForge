"""Schema-driven operation catalog for the workbench GUI.

The workbench must expose **every** registered operation, not just the handful
wired as one-click switches. Rather than hard-code that list, this module reads
the registry's JSON schemas and turns them into a flat, Streamlit-free
description a UI can render generically:

- :func:`basic_ops` / :func:`advanced_ops` — the registry's ``routine`` and
  ``advanced`` tiers, so a "basic" vs "advanced" split needs no extra metadata.
- :func:`op_params` — normalised :class:`OpParam` records covering every schema
  shape in use: booleans, integers, numbers, strings, ``enum`` strings, arrays
  of string/number, ``anyOf`` unions (e.g. ``sort.columns`` string-or-array,
  ``compute_logd.pH`` number-or-array, ``add_constant_column.value``) and file
  paths.
- :func:`op_available` — whether the workbench can run an op at all, with the
  reason when it cannot (an op that merges an external dataset is CLI-only).
- :func:`build_params` / :func:`parse_param_value` — coerce raw widget input
  into schema-valid parameters, then validate through the op's own schema so a
  bad form fails closed exactly like a bad plan.

Nothing here imports Streamlit, Qt or the engine handlers, so the catalog is
unit-testable in isolation and can drive the Streamlit app, a future desktop
GUI, or a script exporter identically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from rdkitai.engine.registry import (
    META_KEY,
    OBJECT_PARAM_NAMES,
    PATH_PARAM_NAMES,
    REGISTRY,
    Op,
    numeric_bounds,
)

# ---------------------------------------------------------------------------
# Widget kinds — what a GUI should draw for one parameter.
# ---------------------------------------------------------------------------
KIND_BOOL = "bool"
KIND_INT = "int"
KIND_FLOAT = "float"
KIND_STR = "str"
KIND_ENUM = "enum"
KIND_STR_LIST = "str_list"
KIND_FLOAT_LIST = "float_list"
KIND_PATH = "path"
KIND_ANY = "any"

#: Sentinel: the parameter declares no default (it must be supplied).
NO_DEFAULT = object()

_LIST_SPLIT = re.compile(r"[,\n]")


@dataclass(frozen=True)
class OpParam:
    """One renderable parameter of an operation."""

    name: str
    kind: str
    default: Any = NO_DEFAULT
    required: bool = False
    enum: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    unit: str = ""
    help: str = ""
    group: str = ""
    tier: str = "advanced"
    available: bool = True
    unavailable_reason: str = ""

    @property
    def has_default(self) -> bool:
        return self.default is not NO_DEFAULT



# ---------------------------------------------------------------------------
# Schema introspection
# ---------------------------------------------------------------------------
def _meta(prop: dict[str, Any]) -> dict[str, Any]:
    meta = prop.get(META_KEY)
    return meta if isinstance(meta, dict) else {}


def _default(prop: dict[str, Any]) -> Any:
    meta = _meta(prop)
    if "default" in meta:
        return meta["default"]
    if "default" in prop:
        return prop["default"]
    return NO_DEFAULT


def _param_kind(name: str, prop: dict[str, Any]) -> str:
    """Map one JSON-schema property to a widget kind."""
    if name in OBJECT_PARAM_NAMES:
        return KIND_ANY

    branches = prop.get("anyOf")
    if isinstance(branches, list) and branches:
        types: list[Any] = []
        has_array = False
        item_type: Any = None
        for branch in branches:
            if not isinstance(branch, dict):
                continue
            types.append(branch.get("type"))
            if branch.get("type") == "array":
                has_array = True
                items = branch.get("items", {})
                item_type = items.get("type") if isinstance(items, dict) else None
        if has_array:
            return KIND_FLOAT_LIST if item_type in ("number", "integer") else KIND_STR_LIST
        if types and all(t == "integer" for t in types):
            return KIND_INT
        if types and all(t in ("number", "integer") for t in types):
            return KIND_FLOAT
        return KIND_ANY

    type_ = prop.get("type")
    if type_ == "boolean":
        return KIND_BOOL
    if type_ == "integer":
        return KIND_INT
    if type_ == "number":
        return KIND_FLOAT
    if type_ == "array":
        items = prop.get("items", {})
        item_type = items.get("type") if isinstance(items, dict) else None
        return KIND_FLOAT_LIST if item_type in ("number", "integer") else KIND_STR_LIST
    if type_ == "string":
        if prop.get("enum"):
            return KIND_ENUM
        if name in PATH_PARAM_NAMES:
            return KIND_PATH
        return KIND_STR
    return KIND_ANY


def _param_from_prop(name: str, prop: dict[str, Any], required: set[str]) -> OpParam:
    meta = _meta(prop)
    kind = _param_kind(name, prop)
    minimum, maximum = numeric_bounds(prop)

    available = True
    reason = ""
    if name in OBJECT_PARAM_NAMES:
        available = False
        reason = (
            f"parameter {name!r} carries a live object; supply it from code, "
            "not the workbench"
        )

    enum: tuple[str, ...] = ()
    if kind == KIND_ENUM:
        enum = tuple(str(value) for value in (prop.get("enum") or ()))

    return OpParam(
        name=name,
        kind=kind,
        default=_default(prop),
        required=name in required,
        enum=enum,
        minimum=minimum,
        maximum=maximum,
        unit=str(meta.get("unit", "") or ""),
        help=str(meta.get("help", "") or ""),
        group=str(meta.get("group", "") or ""),
        tier=str(meta.get("tier", "advanced") or "advanced"),
        available=available,
        unavailable_reason=reason,
    )


# ---------------------------------------------------------------------------
# Listing — basic / advanced / by category
# ---------------------------------------------------------------------------
def basic_ops() -> list[str]:
    """Operations a user may run one-click (registry ``routine`` tier)."""
    return REGISTRY.routine_names()


def advanced_ops() -> list[str]:
    """Operations that require explicit intent (registry ``advanced`` tier)."""
    return REGISTRY.advanced_names()


def all_ops() -> list[str]:
    """Every registered operation name."""
    return REGISTRY.names()


def ops_by_category(tier: str | None = None) -> dict[str, list[str]]:
    """Operations grouped by category, optionally filtered to one *tier*."""
    out: dict[str, list[str]] = {}
    for name in REGISTRY.names():
        op = REGISTRY.get(name)
        if tier is not None and op.tier != tier:
            continue
        out.setdefault(op.category, []).append(name)
    return {key: sorted(value) for key, value in sorted(out.items())}


def op_summary(name: str) -> dict[str, Any]:
    """Return a browser-friendly description of one operation."""
    op = REGISTRY.get(name)
    available, reason = op_available(op)
    return {
        "op": op.name,
        "category": op.category,
        "tier": op.tier,
        "output": op.output,
        "row_producing": op.row_producing,
        "reversible": op.reversible,
        "available": available,
        "reason": reason,
        "description": op.docstring,
    }


# ---------------------------------------------------------------------------
# Parameter coercion
# ---------------------------------------------------------------------------
def _split_list(raw: Any, cast: Any) -> list[Any]:
    """Split a comma/newline string (or pass a sequence through) and cast."""
    if isinstance(raw, (list, tuple)):
        items: list[Any] = list(raw)
    else:
        text = "" if raw is None else str(raw)
        items = _LIST_SPLIT.split(text)
    out: list[Any] = []
    for item in items:
        token = str(item).strip()
        if token == "":
            continue
        out.append(cast(token))
    return out


def parse_param_value(spec: OpParam, raw: Any) -> Any:
    """Coerce raw widget input *raw* into a schema-valid value for *spec*."""
    if spec.kind == KIND_BOOL:
        return bool(raw)
    if spec.kind == KIND_INT:
        return int(raw)
    if spec.kind == KIND_FLOAT:
        return float(raw)
    if spec.kind in (KIND_STR, KIND_ENUM, KIND_PATH):
        return "" if raw is None else str(raw)
    if spec.kind == KIND_STR_LIST:
        return _split_list(raw, str)
    if spec.kind == KIND_FLOAT_LIST:
        return _split_list(raw, float)
    # KIND_ANY: pass through, stringifying only ``None``.
    return raw


def _is_unset(spec: OpParam, raw: Any) -> bool:
    if raw is None:
        return True
    return (
        isinstance(raw, str)
        and raw.strip() == ""
        and spec.kind not in (KIND_STR_LIST, KIND_FLOAT_LIST)
    )


def build_params(op: Op, values: dict[str, Any]) -> dict[str, Any]:
    """Build validated parameters for *op* from raw widget *values*.

    Unset optionals fall back to their declared default; unset required
    parameters raise :class:`ValueError`. The result is validated against the
    op's own schema (``op.validate_params``), so a form can never queue a step
    the engine would reject.
    """
    params: dict[str, Any] = {}
    for spec in op_params(op):
        if spec.name not in values or _is_unset(spec, values[spec.name]):
            if spec.has_default:
                params[spec.name] = _copy_default(spec.default)
            elif spec.required:
                raise ValueError(
                    f"missing required parameter {spec.name!r} for {op.name!r}"
                )
            continue
        params[spec.name] = parse_param_value(spec, values[spec.name])
    op.validate_params(params)
    return params


def _copy_default(value: Any) -> Any:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, dict):
        return dict(value)
    return value


def op_params(op: Op) -> list[OpParam]:
    """Return the renderable parameters of *op*, in schema order."""
    props = op.schema.get("properties", {})
    if not isinstance(props, dict):
        return []
    required = set(op.schema.get("required", []) or [])
    return [
        _param_from_prop(name, prop, required)
        for name, prop in props.items()
        if isinstance(prop, dict)
    ]


def op_available(op: Op) -> tuple[bool, str]:
    """Return ``(runnable_from_workbench, reason_if_not)`` for *op*.

    An op is not runnable when it needs a live object (a second ``Dataset``,
    a molecule) or, like ``merge_datasets``, declares a row-producing contract
    with no parameters at all — it merges an external file the workbench does
    not have.
    """
    props = op.schema.get("properties", {})
    if op.row_producing and not props:
        return (
            False,
            "merges an external dataset; use the CLI or a script export",
        )
    for spec in op_params(op):
        if not spec.available:
            return False, spec.unavailable_reason
    return True, ""
