"""The operation registry — the only set of tools the LLM may select from.

Every operation declares:

- ``name``         unique registry key
- ``schema``       a JSON schema for its parameters
- ``docstring``    human-readable description (shown to the model)
- ``reversible``   whether it can be undone by the GUI undo stack
- ``handler``      ``Callable[[Dataset, dict], Dataset]``
- ``tier``         ``routine`` (one-click) or ``advanced`` (needs intent)
- ``output``       ``frame``, ``sidecar`` (artifact) or ``new_dataset``
- ``row_producing`` whether output rows != input rows (I16)

Per-parameter metadata lives inside the schema under ``x-rdkitai``:
``{tier, default, unit, help, group}``. ``validate_schemas()`` enforces the
plan-2.md P3.1 contract, so a routine op can never grow a parameter wall and a
dangerous plan fails closed at the schema level.

The planner can *only* pick names from this registry; it never writes code.
All parameters are validated against the operation's JSON schema before the
handler runs, so an out-of-contract plan fails closed.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator, validate

from rdkitai.engine.dataset import Dataset

#: Schema keyword holding the RDKitAI-specific parameter metadata.
META_KEY = "x-rdkitai"
#: Valid operation tiers (plan §7).
TIERS = ("routine", "advanced")
#: Valid output kinds (P3.1): sidecar artifacts never enter the DataFrame.
OUTPUT_KINDS = ("frame", "sidecar", "new_dataset")
#: Reserved prefix for engine-derived columns (P3.1).
RESERVED_COLUMN_PREFIX = "_rdkitai_"

_UNSET = object()

#: Parameter names that may carry a file path — never allowed in an AI plan (I17).
PATH_PARAM_NAMES = frozenset(
    {
        "path",
        "paths",
        "file",
        "files",
        "input",
        "output",
        "input_path",
        "output_path",
        "dataset_path",
        "salt_list",
    }
)
#: Parameter names that may carry an object — never allowed in an AI plan (I17).
OBJECT_PARAM_NAMES = frozenset({"dataset", "datasets", "mol", "mols"})


class UnknownOpError(KeyError):
    """Raised when a plan references an operation that is not registered."""


class ParamValidationError(ValueError):
    """Raised when plan parameters fail an operation's JSON schema."""


def _with_meta(
    prop: dict[str, Any],
    *,
    tier: str,
    default: Any,
    unit: str | None,
    help_text: str,
    group: str,
) -> dict[str, Any]:
    if tier not in TIERS:
        raise ValueError(f"parameter tier must be one of {TIERS}, got {tier!r}")
    meta: dict[str, Any] = {"tier": tier}
    if default is not _UNSET:
        # Mirror the default at the property root so existing UI/export code
        # that reads ``property["default"]`` keeps working.
        prop["default"] = default
        meta["default"] = default
    if unit is not None:
        meta["unit"] = unit
    if help_text:
        meta["help"] = help_text
    if group:
        meta["group"] = group
    prop[META_KEY] = meta
    return prop


def param(
    type_: str,
    *,
    tier: str = "advanced",
    default: Any = _UNSET,
    unit: str | None = None,
    help: str = "",
    group: str = "",
    **constraints: Any,
) -> dict[str, Any]:
    """Build one JSON-schema property with embedded ``x-rdkitai`` metadata.

    ``default`` prefills UI forms and preset resolution; it is never injected
    into an execution that did not ask for it.
    """
    prop: dict[str, Any] = {"type": type_, **constraints}
    return _with_meta(prop, tier=tier, default=default, unit=unit, help_text=help, group=group)


def param_any(
    branches: list[dict[str, Any]],
    *,
    tier: str = "advanced",
    default: Any = _UNSET,
    unit: str | None = None,
    help: str = "",
    group: str = "",
) -> dict[str, Any]:
    """Build an ``anyOf`` property with embedded ``x-rdkitai`` metadata."""
    prop: dict[str, Any] = {"anyOf": branches}
    return _with_meta(prop, tier=tier, default=default, unit=unit, help_text=help, group=group)


def op_schema(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    """Build an op parameter schema (objects with no unknown properties)."""
    return {
        "type": "object",
        "properties": props,
        "required": required or [],
        "additionalProperties": False,
    }


def _prop_meta(prop: dict[str, Any]) -> dict[str, Any]:
    meta = prop.get(META_KEY)
    return meta if isinstance(meta, dict) else {}


def _prop_default(prop: dict[str, Any]) -> Any:
    meta = _prop_meta(prop)
    if "default" in meta:
        return meta["default"]
    return prop.get("default", _UNSET)


def _numeric_props(prop: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the numeric sub-schemas of *prop* (root or ``anyOf`` branches)."""
    if prop.get("type") in ("number", "integer"):
        return [prop]
    out: list[dict[str, Any]] = []
    for branch in prop.get("anyOf", []) or []:
        if not isinstance(branch, dict):
            continue
        if branch.get("type") in ("number", "integer"):
            out.append(branch)
        elif branch.get("type") == "array":
            items = branch.get("items", {})
            if isinstance(items, dict) and items.get("type") in ("number", "integer"):
                out.append(items)
    return out


def numeric_bounds(prop: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return the ``(minimum, maximum)`` envelope of a numeric property."""
    bounds = [(sub.get("minimum"), sub.get("maximum")) for sub in _numeric_props(prop)]
    if not bounds:
        return (None, None)
    lows = [lo for lo, _ in bounds if lo is not None]
    highs = [hi for _, hi in bounds if hi is not None]
    return (min(lows) if lows else None, max(highs) if highs else None)


@dataclass(frozen=True)
class Op:
    """One registered engine operation."""

    name: str
    schema: dict[str, Any]
    handler: Callable[[Dataset, dict[str, Any]], Dataset]
    docstring: str = ""
    reversible: bool = True
    category: str = "general"
    tier: str = "advanced"
    output: str = "frame"
    row_producing: bool = False  # True when output rows != input rows (I16)

    def validate_params(self, params: dict[str, Any]) -> None:
        """Validate *params* against this operation's JSON schema.

        Raises:
            ParamValidationError: if the parameters do not conform.
        """
        try:
            validate(instance=params, schema=self.schema, cls=Draft202012Validator)
        except Exception as exc:  # jsonschema.ValidationError and friends
            raise ParamValidationError(
                f"Op {self.name!r} rejected params {params!r}: {exc}"
            ) from exc

    def param_meta(self, name: str) -> dict[str, Any]:
        """Return the ``x-rdkitai`` metadata for one parameter (may be empty)."""
        prop = self.schema.get("properties", {}).get(name)
        return _prop_meta(prop) if isinstance(prop, dict) else {}


class OpRegistry:
    """A validated collection of :class:`Op` entries."""

    def __init__(self) -> None:
        self._ops: dict[str, Op] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    def register(self, op: Op) -> Op:
        """Add *op*; fail closed on a duplicate name."""
        if op.name in self._ops:
            raise ValueError(f"Op {op.name!r} is already registered")
        self._ops[op.name] = op
        return op

    def register_many(self, ops: list[Op]) -> None:
        for op in ops:
            self.register(op)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def names(self) -> list[str]:
        return sorted(self._ops)

    def categories(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for name, op in self._ops.items():
            out.setdefault(op.category, []).append(name)
        return {k: sorted(v) for k, v in out.items()}

    def routine_names(self) -> list[str]:
        """Operations a user (or the planner) may pick one-click."""
        return sorted(name for name, op in self._ops.items() if op.tier == "routine")

    def advanced_names(self) -> list[str]:
        """Operations that require explicit user intent (P3.4)."""
        return sorted(name for name, op in self._ops.items() if op.tier == "advanced")

    def get(self, name: str) -> Op:
        try:
            return self._ops[name]
        except KeyError as exc:
            raise UnknownOpError(f"Unknown operation {name!r}. Registered: {self.names()}") from exc

    def __contains__(self, name: str) -> bool:
        return name in self._ops

    def __len__(self) -> int:
        return len(self._ops)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def execute(
        self,
        name: str,
        dataset: Dataset,
        params: dict[str, Any],
        *,
        atomic: bool = True,
    ) -> Dataset:
        """Validate *params* and run the named operation on *dataset*.

        The handler runs against a transaction clone (P2.6): a failure or a
        cancellation leaves the caller's dataset untouched (I14).
        """
        from rdkitai.engine.transaction import run_atomic

        op = self.get(name)
        params = params or {}
        op.validate_params(params)
        before = len(dataset.history)
        # Input size, captured before the handler runs: telemetry must reflect
        # the work requested, not the (possibly much smaller) output.
        rows_in = len(dataset)
        started = time.perf_counter()
        try:
            if atomic:
                result = run_atomic(dataset, op.handler, params)
            else:
                result = op.handler(dataset, params)
                if result is None:
                    result = dataset
        except Exception as exc:
            from rdkitai.engine.executor import CancelledError

            if isinstance(exc, CancelledError):
                # A cancelled run is still a usage event (P3.5 ``cancelled``).
                elapsed = (time.perf_counter() - started) * 1000.0
                _record_usage(op, rows_in, params, elapsed, cancelled=True)
            raise
        duration_ms = (time.perf_counter() - started) * 1000.0
        n_new = (
            len(result.history) - before
            if result is dataset
            else len(result.history)
        )
        if n_new > 0:
            result.annotate_last(n_new, params, name=op.name)
        _record_usage(op, rows_in, params, duration_ms)
        return result

    def plan_to_steps(self, plan: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """Extract ``[(op_name, params), ...]`` from a parsed plan.

        A plan is ``{"steps": [{"op": ..., "params": {...}, "why": ...}, ...]}``.
        """
        steps = plan.get("steps", [])
        if not isinstance(steps, list):
            raise ParamValidationError("Plan 'steps' must be a list")
        out: list[tuple[str, dict[str, Any]]] = []
        for i, step in enumerate(steps):
            if not isinstance(step, dict):
                raise ParamValidationError(f"Plan step {i} is not an object")
            name = step.get("op")
            if not isinstance(name, str) or not name:
                raise ParamValidationError(f"Plan step {i} is missing an 'op' name")
            params = step.get("params", {})
            if not isinstance(params, dict):
                raise ParamValidationError(f"Plan step {i} 'params' must be an object")
            out.append((name, params))
        return out

    # ------------------------------------------------------------------
    # Schema self-validation (exit tests 3.1)
    # ------------------------------------------------------------------
    def validate_schemas(self) -> list[str]:
        """Validate every registered op against the P3.1 metadata contract.

        Returns a list of problem descriptions (empty = all valid).
        """
        problems: list[str] = []
        for name, op in self._ops.items():
            problems.extend(_validate_op(name, op))
        return problems


def changed_params(op: Op, params: dict[str, Any]) -> list[str]:
    """Names of *params* whose value differs from the declared default.

    Only names are returned — never values — so the usage log can never carry
    structures (P3.5).
    """
    props = op.schema.get("properties", {})
    changed: list[str] = []
    for key, value in params.items():
        prop = props.get(key)
        default = _prop_default(prop) if isinstance(prop, dict) else _UNSET
        if default is _UNSET or value != default:
            changed.append(key)
    return sorted(changed)


def _validate_op(name: str, op: Op) -> list[str]:
    problems: list[str] = []
    if not isinstance(op.schema, dict):
        return [f"{name}: schema is not a dict"]
    try:
        Draft202012Validator.check_schema(op.schema)
    except Exception as exc:
        problems.append(f"{name}: {exc}")
    if not isinstance(op.docstring, str) or not op.docstring.strip():
        problems.append(f"{name}: missing docstring")

    if op.tier not in TIERS:
        problems.append(f"{name}: tier must be one of {TIERS}, got {op.tier!r}")
    if op.output not in OUTPUT_KINDS:
        problems.append(f"{name}: output must be one of {OUTPUT_KINDS}, got {op.output!r}")
    if op.output == "new_dataset" and not op.row_producing:
        problems.append(f"{name}: output 'new_dataset' requires row_producing=True")

    props = op.schema.get("properties", {})
    if not isinstance(props, dict):
        return problems + [f"{name}: schema 'properties' is not an object"]
    required = set(op.schema.get("required", []) or [])
    routine_params = 0

    for prop_name, prop in props.items():
        if not isinstance(prop, dict):
            problems.append(f"{name}.{prop_name}: property schema is not an object")
            continue
        meta = _prop_meta(prop)
        if not meta:
            problems.append(f"{name}.{prop_name}: missing {META_KEY} metadata")
            continue
        tier = meta.get("tier")
        if tier not in TIERS:
            problems.append(f"{name}.{prop_name}: metadata tier must be one of {TIERS}")
            continue
        if tier == "routine":
            routine_params += 1

        for sub in _numeric_props(prop):
            lo, hi = sub.get("minimum"), sub.get("maximum")
            if lo is None or hi is None:
                problems.append(
                    f"{name}.{prop_name}: numeric parameters must declare "
                    f"minimum and maximum (got {lo!r}, {hi!r})"
                )
            elif lo > hi:
                problems.append(f"{name}.{prop_name}: minimum {lo} > maximum {hi}")

        if prop_name in required:
            has_default = "default" in meta
            if not has_default and tier != "advanced" and op.tier != "advanced":
                problems.append(
                    f"{name}.{prop_name}: required parameter has no default and "
                    "is not advanced — a routine op must be runnable as-is"
                )

        if prop_name == "column":
            default = _prop_default(prop)
            reserved_ok = isinstance(default, str) and default.startswith(RESERVED_COLUMN_PREFIX)
            if isinstance(default, str) and default.startswith("_") and not reserved_ok:
                problems.append(
                    f"{name}.{prop_name}: derived column {default!r} must use the "
                    f"reserved prefix {RESERVED_COLUMN_PREFIX!r}"
                )

    if op.tier == "routine" and routine_params > 4:
        problems.append(
            f"{name}: routine op exposes {routine_params} routine parameters "
            "(max 4) — move the rest to advanced"
        )
    return problems


def _record_usage(
    op: Op,
    dataset_rows: int,
    params: dict[str, Any],
    duration_ms: float,
    *,
    cancelled: bool = False,
) -> None:
    """Append one local usage event (opt-in, P3.5). Never raises."""
    try:
        from rdkitai.core.usage import record_op

        record_op(
            op.name,
            dataset_rows=dataset_rows,
            params_changed=changed_params(op, params),
            duration_ms=duration_ms,
            cancelled=cancelled,
        )
    except Exception:  # noqa: BLE001 — telemetry must never break an op
        return



# Module-level singleton — populated by the ops_* modules.
REGISTRY = OpRegistry()
