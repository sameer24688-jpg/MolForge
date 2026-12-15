"""The strict JSON plan schema the model must return."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator, validate


class PlanSchemaError(ValueError):
    """Raised when the model's plan does not conform to the JSON schema."""


STEP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "op": {"type": "string"},
        "params": {"type": "object"},
        "why": {"type": "string"},
    },
    "required": ["op", "params"],
    "additionalProperties": True,  # allow the model to add harmless commentary
}

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "steps": {"type": "array", "items": STEP_SCHEMA},
    },
    "required": ["steps"],
    "additionalProperties": True,
}

SYSTEM_PROMPT: str = (
    "You are a chemistry workflow planner. You do NOT process data; you only "
    "emit a JSON plan of whitelisted tool calls. Respond ONLY with JSON of the "
    'form {"steps": [{"op": "...", "params": {...}, "why": "..."}]}. '
    "Every 'op' must be one of the operation names provided in the context. "
    "Never include SMILES, InChI, molblocks, or raw file contents in your response."
)


def validate_plan_json(plan: dict[str, Any]) -> None:
    """Validate a parsed plan against PLAN_SCHEMA."""
    try:
        validate(instance=plan, schema=PLAN_SCHEMA, cls=Draft202012Validator)
    except Exception as exc:
        raise PlanSchemaError(f"plan does not match schema: {exc}") from exc
