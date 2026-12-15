"""AI planner — schema-only context, strict egress filtering, JSON plans.

The planner never sends cell values. It builds a schema-only context
(column names, row counts, aggregate statistics), passes the outbound
payload through the egress filter (fail-closed), calls the provider, and
parses the returned JSON plan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from rdkitai.ai.providers import ProviderSpec
from rdkitai.ai.safety import validate_plan
from rdkitai.ai.schemas import SYSTEM_PROMPT, validate_plan_json
from rdkitai.engine.dataset import Dataset
from rdkitai.privacy.egress_filter import EgressViolation, sanitize_payload
from rdkitai.privacy.policy import PrivacyTier


class ZdrError(RuntimeError):  # noqa: N818 — documented name; aliased below for parity
    """Raised when STRICT mode cannot be guaranteed (training-capable routing)."""


ZdrViolation = ZdrError


class PlannerError(RuntimeError):
    """Raised when the model's reply cannot be turned into a valid plan."""


@dataclass
class PlanContext:
    """Schema-only summary of a Dataset that is safe to send."""

    columns: list[str]
    n_rows: int
    aggregates: dict[str, Any]
    operation_names: list[str]

    def to_text(self) -> str:
        lines = [
            f"Columns: {', '.join(self.columns)}",
            f"Row count: {self.n_rows}",
        ]
        if self.aggregates:
            agg = ", ".join(f"{k}={v}" for k, v in self.aggregates.items())
            lines.append(f"Aggregates: {agg}")
        lines.append("Available operations:")
        for name in self.operation_names:
            lines.append(f"  - {name}")
        return "\n".join(lines)


def build_context(
    dataset: Dataset,
    tier: PrivacyTier = PrivacyTier.STRICT,
    operation_names: list[str] | None = None,
) -> PlanContext:
    """Build a schema-only context, excluding structural columns.

    Under STRICT, any structural column (SMILES, InChI, InChIKey, SMARTS,
    molblock, scaffold) is omitted and aggregate stats are computed only on
    non-structural numeric columns.
    """
    from rdkitai.engine.registry import REGISTRY

    structural = {
        "SMILES",
        "InChI",
        "InChIKey",
        "SMARTS",
        "MolBlock",
        "SDF",
        "CDXML",
        "SVG",
        "CanonicalSMILES",
        "MurckoScaffold",
        "MCS",
    }
    safe_columns = [c for c in dataset.columns if c not in structural]

    aggregates: dict[str, Any] = {}
    for col in safe_columns:
        stats = _streaming_stats(dataset, col)
        if stats is not None:
            aggregates[col] = stats

    if operation_names is None:
        # P3.4: the planner context lists routine operations only. Advanced
        # ops stay reachable through the registry but require the user to name
        # them, so they are not advertised to the model.
        operation_names = REGISTRY.routine_names()

    return PlanContext(
        columns=safe_columns,
        n_rows=len(dataset),
        aggregates=aggregates,
        operation_names=operation_names,
    )


def _streaming_stats(dataset: Dataset, column: str) -> dict[str, float] | None:
    """Numeric mean/min/max for one column, read chunk by chunk.

    ``dataset.df`` would materialise an out-of-core dataset into RAM (and switch
    it back to in-memory mode), so a plain "ask the assistant" question would
    silently defeat the large-library design. Streaming keeps the footprint
    bounded to one chunk.
    """
    total = 0.0
    count = 0
    lo: float | None = None
    hi: float | None = None
    for chunk in dataset.iter_chunks([column]):
        try:
            numeric = chunk[column].astype(float)
        except (ValueError, TypeError):
            return None
        numeric = numeric.dropna()
        if numeric.empty:
            continue
        total += float(numeric.sum())
        count += int(len(numeric))
        chunk_lo = float(numeric.min())
        chunk_hi = float(numeric.max())
        lo = chunk_lo if lo is None else min(lo, chunk_lo)
        hi = chunk_hi if hi is None else max(hi, chunk_hi)
    if not count or lo is None or hi is None:
        return None
    return {"mean": round(total / count, 3), "min": round(lo, 3), "max": round(hi, 3)}


class Planner:
    """Turns a natural-language prompt into a validated JSON plan."""

    def __init__(
        self,
        provider: ProviderSpec,
        client: Any,
        tier: PrivacyTier = PrivacyTier.STRICT,
        enforce_zdr: bool = True,
        model: str | None = None,
    ) -> None:
        self.provider = provider
        self.client = client
        self.tier = tier
        self.enforce_zdr = enforce_zdr
        # An explicit model (from the user's config) wins over the provider default.
        self._explicit_model = (model or "").strip() or None

    # ------------------------------------------------------------------
    def plan(self, prompt: str, dataset: Dataset) -> dict[str, Any]:
        """Build context, call the provider, and return a validated plan."""
        context = build_context(dataset, tier=self.tier)
        return self.plan_with_context(prompt, context)

    def plan_with_context(self, prompt: str, context: PlanContext) -> dict[str, Any]:
        payload = self._build_payload(prompt, context)
        # Every outbound payload passes through the egress filter (fail-closed)
        try:
            sanitize_payload(payload, self.tier)
        except EgressViolation:
            raise  # never send
        raw = self._call_provider(payload)
        plan = self._parse_plan(raw)
        validate_plan_json(plan)
        validate_plan(plan, user_text=prompt)
        return plan

    def _build_payload(self, prompt: str, context: PlanContext) -> str:
        text = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Dataset schema:\n{context.to_text()}\n\n"
            f"User request: {prompt}"
        )
        return text

    def _call_provider(self, payload: str) -> str:
        """Call an OpenAI-compatible chat completion; return the text reply."""
        if self.tier == PrivacyTier.LOCAL_ONLY:
            raise PlannerError("LOCAL_ONLY tier requires a local provider; no network call.")

        extra_headers = {}
        if self.provider.supports_zdr and self.enforce_zdr:
            # OpenRouter: request zero-data-retention routing on every call.
            extra_headers["HTTP-Referer"] = "https://rdkitai.local"
            extra_headers["X-Title"] = "MolForge"
            extra_headers["X-No-Retention"] = "1"

        messages = [
            {"role": "system", "content": "You return JSON only."},
            {"role": "user", "content": payload},
        ]
        try:
            if self.provider.api_type == "anthropic":
                messages_api = getattr(self.client, "messages", None)
                if messages_api is None:
                    raise PlannerError("Anthropic provider requires a Messages API client")
                response = messages_api.create(
                    model=self._model(),
                    messages=[{"role": "user", "content": payload}],
                    temperature=0.0,
                    max_tokens=1024,
                    system="You return JSON only.",
                )
            else:
                response = self.client.chat.completions.create(
                    model=self._model(),
                    messages=messages,
                    temperature=0.0,
                    extra_headers=extra_headers,
                )
        except Exception as exc:  # noqa: BLE001 — surface as PlannerError
            raise PlannerError(f"provider call failed: {exc}") from exc

        content = response.choices[0].message.content if response.choices else ""
        self._check_zdr(response)
        return content or ""

    def _model(self) -> str:
        if self._explicit_model:
            return self._explicit_model
        return self.provider.models[0] if self.provider.models else ""

    def _check_zdr(self, response: Any) -> None:
        """Refuse STRICT if the provider routed to a training-capable model."""
        if self.tier != PrivacyTier.STRICT or not self.enforce_zdr:
            return
        if self.provider.supports_zdr and self.provider.training_capable:
            routing = getattr(response, "provider", None) or getattr(
                getattr(response, "metadata", None), "zdr", None
            )
            if routing and isinstance(routing, dict) and routing.get("zdr") is False:
                raise ZdrViolation(
                    "OpenRouter routed this request to a non-ZDR (training-capable) "
                    "endpoint; blocked under STRICT tier."
                )

    def _parse_plan(self, raw: str) -> dict[str, Any]:
        """Extract a JSON plan from the model reply."""
        text = raw.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        try:
            plan = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PlannerError(f"model returned malformed JSON: {exc}") from exc
        if not isinstance(plan, dict):
            raise PlannerError("model plan must be a JSON object")
        return plan
