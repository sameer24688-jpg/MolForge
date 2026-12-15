"""Versioned presets — named workflows that expand to explicit ops (D4).

A preset is a *description*, never an execution shortcut: ``resolve()`` turns
it into an explicit ``[(op_name, resolved_params), ...]`` list, with every
parameter default filled from the op schema, before anything runs. Presets are
versioned (``clean-v1``), may not contain row-producing ops, and abort the
whole run — no partial execution — when resolution fails.

Presets live in ``engine/data/presets/*.yaml``::

    name: clean-v1
    version: 1
    row_preserving: true
    inputs: {}                 # name -> {required: bool, default: any}
    steps:
      - op: sanitize
      - preset: clean-v1       # nested preset expansion

Step parameter values of the form ``"$query"`` are substituted from the
``inputs`` mapping. History records the resolved ops; the preset name and
version are attached to the first step's recorded output params.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import META_KEY, REGISTRY

_PRESET_DIR = Path(__file__).resolve().parent / "data" / "presets"
_PLACEHOLDER = re.compile(r"^\$([A-Za-z_][A-Za-z0-9_]*)$")


class PresetError(ValueError):
    """Raised when a preset cannot be resolved; nothing has executed."""


@dataclass(frozen=True)
class PresetStep:
    """One step: either a concrete op with params, or a nested preset."""

    op: str | None = None
    preset: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Preset:
    """A named, versioned workflow that resolves to explicit operations."""

    name: str
    version: int = 1
    row_preserving: bool = True
    steps: tuple[PresetStep, ...] = ()
    inputs: dict[str, dict[str, Any]] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def resolve(self, **inputs: Any) -> list[tuple[str, dict[str, Any]]]:
        """Expand to explicit ``(op, resolved_params)`` steps.

        Raises:
            PresetError: on an unknown/missing input, an invalid step, or a
                nested preset that (directly or indirectly) includes itself.
        """
        return self._resolve(inputs, stack=())

    def _resolve(
        self, inputs: dict[str, Any], stack: tuple[str, ...]
    ) -> list[tuple[str, dict[str, Any]]]:
        # ``stack`` holds the presets currently being expanded. Re-entering one
        # of them would recurse forever, so fail closed with a named cycle.
        if self.name in stack:
            cycle = " -> ".join((*stack, self.name))
            raise PresetError(f"preset cycle detected: {cycle}")
        unknown = sorted(set(inputs) - set(self.inputs))
        if unknown:
            raise PresetError(
                f"preset {self.name!r} does not take input(s) {unknown}; "
                f"declared: {sorted(self.inputs)}"
            )
        values = self._input_values(inputs)

        resolved: list[tuple[str, dict[str, Any]]] = []
        for index, step in enumerate(self.steps):
            if step.preset:
                nested = get_preset(step.preset)
                sub = {k: v for k, v in values.items() if k in nested.inputs}
                resolved.extend(nested._resolve(sub, stack=(*stack, self.name)))
                continue
            if not step.op:
                raise PresetError(f"preset {self.name!r} step {index} has neither op nor preset")
            params = _substitute(step.params, values, preset=self.name, index=index)
            resolved.append((step.op, _resolve_params(step.op, params, self.name, index)))
        return resolved

    def _input_values(self, inputs: dict[str, Any]) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for name, spec in self.inputs.items():
            if name in inputs:
                values[name] = inputs[name]
            elif "default" in spec:
                values[name] = spec["default"]
            elif spec.get("required", True):
                raise PresetError(f"preset {self.name!r} requires input {name!r}")
            else:
                values[name] = None
        return values


def _substitute(value: Any, values: dict[str, Any], *, preset: str, index: int) -> Any:
    if isinstance(value, str):
        match = _PLACEHOLDER.match(value)
        if match:
            key = match.group(1)
            if key not in values:
                raise PresetError(
                    f"preset {preset!r} step {index} references unknown input {key!r}"
                )
            return values[key]
        return value
    if isinstance(value, dict):
        return {k: _substitute(v, values, preset=preset, index=index) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, values, preset=preset, index=index) for v in value]
    return value


def _resolve_params(
    op_name: str, params: dict[str, Any], preset: str, index: int
) -> dict[str, Any]:
    """Fill schema defaults and validate one step *before* execution."""
    if op_name not in REGISTRY:
        raise PresetError(f"preset {preset!r} step {index} references unknown op {op_name!r}")
    op = REGISTRY.get(op_name)
    if op.row_producing:
        raise PresetError(
            f"preset {preset!r} step {index}: {op_name!r} is row-producing; "
            "presets may only contain row-preserving ops"
        )
    props = op.schema.get("properties", {})
    unknown = sorted(set(params) - set(props))
    if unknown:
        raise PresetError(
            f"preset {preset!r} step {index} ({op_name}): unknown parameter(s) {unknown}"
        )
    resolved: dict[str, Any] = {}
    for key, prop in props.items():
        if key in params:
            resolved[key] = params[key]
            continue
        meta = prop.get(META_KEY, {}) if isinstance(prop, dict) else {}
        if "default" in meta:
            resolved[key] = _copy_default(meta["default"])
    try:
        op.validate_params(resolved)
    except Exception as exc:  # schema violation → abort the whole preset
        raise PresetError(f"preset {preset!r} step {index} ({op_name}): {exc}") from exc
    return resolved


def _copy_default(value: Any) -> Any:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, dict):
        return dict(value)
    return value


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _from_raw(raw: dict[str, Any], source: str) -> Preset:
    if not isinstance(raw, dict):
        raise PresetError(f"{source}: preset file must contain a mapping")
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise PresetError(f"{source}: missing 'name'")
    if name != Path(source).stem:
        raise PresetError(f"{source}: preset name {name!r} must match the file name")
    steps_raw = raw.get("steps", [])
    if not isinstance(steps_raw, list) or not steps_raw:
        raise PresetError(f"{source}: 'steps' must be a non-empty list")

    steps: list[PresetStep] = []
    for index, step in enumerate(steps_raw):
        if not isinstance(step, dict):
            raise PresetError(f"{source} step {index}: must be a mapping")
        op, nested = step.get("op"), step.get("preset")
        if bool(op) == bool(nested):
            raise PresetError(f"{source} step {index}: exactly one of 'op' or 'preset' is required")
        params = step.get("params", {}) or {}
        if not isinstance(params, dict):
            raise PresetError(f"{source} step {index}: 'params' must be a mapping")
        steps.append(PresetStep(op=op, preset=nested, params=params))

    inputs = raw.get("inputs", {}) or {}
    if not isinstance(inputs, dict):
        raise PresetError(f"{source}: 'inputs' must be a mapping")

    return Preset(
        name=name,
        version=int(raw.get("version", 1)),
        row_preserving=bool(raw.get("row_preserving", True)),
        steps=tuple(steps),
        inputs={str(k): dict(v or {}) for k, v in inputs.items()},
    )


@lru_cache(maxsize=1)
def _load_all() -> dict[str, Preset]:
    presets: dict[str, Preset] = {}
    for path in sorted(_PRESET_DIR.glob("*.yaml")):
        preset = _from_raw(yaml.safe_load(path.read_text(encoding="utf-8")), path.name)
        if preset.name in presets:
            raise PresetError(f"duplicate preset name {preset.name!r} in {path.name}")
        presets[preset.name] = preset
    return presets


def names() -> list[str]:
    """Return the available preset names."""
    return sorted(_load_all())


def get_preset(name: str) -> Preset:
    """Return the preset called *name*."""
    try:
        return _load_all()[name]
    except KeyError as exc:
        raise PresetError(f"unknown preset {name!r}; available: {names()}") from exc


def resolve(name: str, **inputs: Any) -> list[tuple[str, dict[str, Any]]]:
    """Resolve preset *name* to explicit ``(op, params)`` steps."""
    return get_preset(name).resolve(**inputs)


def run_preset(dataset: Dataset, name: str, **inputs: Any) -> Dataset:
    """Resolve and execute preset *name* on *dataset*.

    The whole preset resolves (and validates) before the first op runs, so a
    bad preset never leaves a partially-executed dataset. The first new history
    entry records ``preset``, ``preset_version`` and ``resolved_ops``.
    """
    preset = get_preset(name)
    steps = preset.resolve(**inputs)
    first_new = len(dataset.history)
    for op_name, params in steps:
        REGISTRY.execute(op_name, dataset, params)
    if len(dataset.history) > first_new:
        dataset.annotate_history(
            first_new,
            preset=preset.name,
            preset_version=preset.version,
            resolved_ops=[{"op": op, "params": params} for op, params in steps],
        )
    return dataset
