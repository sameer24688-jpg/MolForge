"""AI safety — plan validation against the registry and the tier map.

The planner may only pick registered operations. On top of that (P3.4):

* **tiers** — routine operations are always allowed; an ``advanced`` operation
  needs an explicit user request (its name must appear in the prompt). The
  planner context advertises routine operations only, and parameter tiers
  drive the GUI form (P5.1) and preset defaults.
* **I17** — a plan may never carry a file path, an object, or a numeric value
  outside a parameter's declared bounds. Validation happens *before*
  execution, so a schema-valid but dangerous plan still fails closed.

``MAX_COMMANDS = 10`` remains the plan-length cap.
"""

from __future__ import annotations

import re
from typing import Any

from rdkitai.engine.registry import (
    META_KEY,
    OBJECT_PARAM_NAMES,
    PATH_PARAM_NAMES,
    REGISTRY,
    numeric_bounds,
)

MAX_COMMANDS = 10

DESTRUCTIVE_OPS = frozenset({"dedupe", "drop_columns", "filter_lipinski", "filter_pains"})

_FILE_SUFFIXES = (
    ".smi",
    ".sdf",
    ".mol",
    ".csv",
    ".tsv",
    ".txt",
    ".cdxml",
    ".cdx",
    ".json",
    ".yaml",
    ".yml",
    ".pkl",
    ".parquet",
    ".xlsx",
)
_ABS_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|~[\\/]|/|\\\\|\.\.?[\\/])")
_SCALARS = (str, int, float, bool, type(None))


class PlanValidationError(ValueError):
    """Raised when a plan is unsafe or malformed."""


def is_known_op(name: str) -> bool:
    return name in REGISTRY


def is_advanced(name: str) -> bool:
    """Return True when *name* is an advanced (intent-required) operation."""
    return name in REGISTRY and REGISTRY.get(name).tier == "advanced"


def advanced_steps(plan: dict[str, Any]) -> list[str]:
    """Names of the advanced operations in *plan* (for the preview banner)."""
    out: list[str] = []
    for step in plan.get("steps", []) or []:
        if isinstance(step, dict):
            name = step.get("op")
            if isinstance(name, str) and is_advanced(name):
                out.append(name)
    return out


def validate_plan(plan: dict[str, Any], *, user_text: str | None = None) -> None:
    """Validate a parsed plan against the whitelist, tiers and I17.

    Args:
        plan: ``{"steps": [{"op": ..., "params": {...}}, ...]}``.
        user_text: the user's request. Required for advanced operations —
            without it they are rejected (fail closed).

    Raises:
        PlanValidationError: on an unknown op, an over-long plan, an advanced
            op the user did not ask for, or an unsafe parameter.
    """
    steps = plan.get("steps", [])
    if not isinstance(steps, list):
        raise PlanValidationError("plan 'steps' must be a list")

    if len(steps) > MAX_COMMANDS:
        raise PlanValidationError(
            f"plan has {len(steps)} steps, exceeding MAX_COMMANDS={MAX_COMMANDS}"
        )

    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise PlanValidationError(f"step {i} is not an object")
        name = step.get("op")
        if not isinstance(name, str) or not name:
            raise PlanValidationError(f"step {i} is missing an op name")
        if name not in REGISTRY:
            raise PlanValidationError(
                f"step {i} references unknown op {name!r}; " f"whitelist: {REGISTRY.names()}"
            )
        op = REGISTRY.get(name)

        if op.tier == "advanced" and not _requested(name, user_text):
            raise PlanValidationError(
                f"step {i} uses advanced op {name!r}; name it in the request to use it"
            )

        params = step.get("params", {}) or {}
        if not isinstance(params, dict):
            raise PlanValidationError(f"step {i} 'params' must be an object")

        props = op.schema.get("properties", {})
        # I17 first: a path/object key gets its specific rejection message.
        for key, value in params.items():
            _reject_unsafe_param(i, name, key, value, props.get(key, {}))
        # Then the schema shape, before anything executes (P3.4): an unknown key
        # would be silently ignored by the handler, and a missing required key
        # would only fail mid-run, after earlier steps changed the dataset.
        unknown = sorted(set(params) - set(props))
        if unknown:
            raise PlanValidationError(
                f"step {i} ({name}) has unknown parameter(s) {unknown}; "
                f"allowed: {sorted(props)}"
            )
        missing = sorted(
            key
            for key in op.schema.get("required", []) or []
            if key not in params and "default" not in _param_meta_of(props.get(key, {}))
        )
        if missing:
            raise PlanValidationError(
                f"step {i} ({name}) is missing required parameter(s) {missing}"
            )


def _reject_unsafe_param(
    index: int,
    op_name: str,
    key: str,
    value: Any,
    prop: dict[str, Any],
) -> None:
    if key in OBJECT_PARAM_NAMES or not _is_json_scalar_or_container(value):
        raise PlanValidationError(
            f"step {index} ({op_name}) parameter {key!r} must be a JSON scalar, "
            "list or object — never a live Python object"
        )
    if key in PATH_PARAM_NAMES:
        raise PlanValidationError(
            f"step {index} ({op_name}) parameter {key!r} is a file/UI-only input "
            "and may never come from a plan"
        )
    if _contains_path(value):
        raise PlanValidationError(
            f"step {index} ({op_name}) parameter {key!r} looks like a file path; "
            "plans may not reference files"
        )
    for sub_value in _numbers(value):
        lo, hi = numeric_bounds(prop) if isinstance(prop, dict) else (None, None)
        if lo is not None and sub_value < lo:
            raise PlanValidationError(
                f"step {index} ({op_name}) parameter {key!r}={sub_value!r} is below "
                f"the declared minimum {lo}"
            )
        if hi is not None and sub_value > hi:
            raise PlanValidationError(
                f"step {index} ({op_name}) parameter {key!r}={sub_value!r} is above "
                f"the declared maximum {hi}"
            )


def _param_meta_of(prop: Any) -> dict[str, Any]:
    """Return the ``x-rdkitai`` metadata of a property schema (may be empty)."""
    if not isinstance(prop, dict):
        return {}
    meta = prop.get(META_KEY)
    return meta if isinstance(meta, dict) else {}


def _is_json_scalar_or_container(value: Any) -> bool:
    if isinstance(value, _SCALARS):
        return True
    if isinstance(value, list):
        return all(_is_json_scalar_or_container(item) for item in value)
    if isinstance(value, dict):
        return all(_is_json_scalar_or_container(item) for item in value.values())
    return False


def _contains_path(value: Any) -> bool:
    if isinstance(value, str):
        return _is_path_like(value)
    if isinstance(value, list):
        return any(_contains_path(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_path(item) for item in value.values())
    return False


def _is_path_like(value: str) -> bool:
    text = value.strip()
    if not text or "\n" in text:
        return False
    if _ABS_PATH.match(text):
        return True
    return text.lower().endswith(_FILE_SUFFIXES)


def _numbers(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, list):
        out: list[float] = []
        for item in value:
            out.extend(_numbers(item))
        return out
    return []


def _requested(name: str, user_text: str | None) -> bool:
    """Return True when the user's own words name *name* (or its short form)."""
    if user_text is None:
        return False
    lowered = user_text.lower()
    if name.lower() in lowered:
        return True
    words = [word for word in name.lower().split("_") if word]
    # "compute" and "filter" are generic prefixes, not evidence of intent.
    core = [word for word in words if word not in {"compute", "filter"}] or words
    tokens = set(re.findall(r"[a-z0-9]+", lowered))
    return all(
        any(token == word or token.startswith(word) for token in tokens) for word in core
    )


def is_destructive_command(name: str) -> bool:
    """Return True for ops that reduce or irreversibly alter data.

    (Kept for parity with the PyMolAI surface; the plan preview uses it to
    flag operations a user may want to double-check.)
    """
    return name in DESTRUCTIVE_OPS
