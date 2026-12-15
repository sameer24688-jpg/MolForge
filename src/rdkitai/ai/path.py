"""AI path bridge — planner construction, execution, and egress accounting (P5.6).

Keeps the Qt window thin: this module builds a :class:`~rdkitai.ai.planner.Planner`
from the config, the keyring, and the privacy tier, and executes an approved plan
step by step through the registry.

Every call that leaves the machine:

- adds its payload size to ``BYTES_SENT`` so the privacy banner moves;
- writes one audit record (``privacy.audit_log.log_event``) with the provider,
  model, tier, byte count, and **no** structure.

``build_planner`` and ``execute_plan`` accept an injected ``client`` and
``runner`` so the end-to-end test can run the whole path with a fake provider.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rdkitai.ai.planner import Planner, PlannerError
from rdkitai.ai.providers import get_provider
from rdkitai.core.config import Config
from rdkitai.engine.dataset import Dataset
from rdkitai.privacy.audit_log import log_event
from rdkitai.privacy.policy import PrivacyTier


class NoApiKeyError(RuntimeError):
    """Raised when the configured provider has no key and is not local."""


@dataclass
class PlanOutcome:
    """Result of one planner call."""

    plan: dict[str, Any]
    bytes_sent: int
    provider: str
    model: str
    tier: str


class _AnthropicMessages:
    def __init__(self, api_key: str, base_url: str) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/") + "/v1/messages"

    def create(self, **kwargs: Any) -> Any:
        body = {
            "model": kwargs["model"],
            "max_tokens": 1024,
            "temperature": kwargs.get("temperature", 0.0),
            "messages": kwargs["messages"],
        }
        if kwargs.get("system"):
            body["system"] = kwargs["system"]
        request = urllib.request.Request(
            self.base_url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))

        content = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        )
        message = type("Message", (), {"content": content})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice], "provider": None})()


class AnthropicClient:
    """Small Anthropic Messages API client for the planner."""

    def __init__(self, api_key: str, base_url: str) -> None:
        self.messages = _AnthropicMessages(api_key, base_url)


def provider_api_key(provider_name: str) -> str | None:
    """Return the keyring key for *provider_name*, or None."""
    from rdkitai.ai.key_store import get_key

    try:
        return get_key(provider_name)
    except Exception:  # noqa: BLE001 — a locked keyring must not crash the app
        return None


def _is_local(provider_name: str) -> bool:
    try:
        return provider_name == "ollama" or not get_provider(provider_name).api_key_env
    except KeyError:
        return False


def build_planner(
    config: Config,
    client: Any = None,
) -> Planner:
    """Build a Planner for the configured provider.

    Raises:
        NoApiKeyError: when the provider needs a key and none is stored.
        PlannerError: when the provider name is unknown.
    """
    provider_name = (config.default_provider or "openrouter").strip()
    try:
        provider = get_provider(provider_name)
    except KeyError as exc:
        raise PlannerError(str(exc)) from exc

    tier = PrivacyTier(config.privacy_tier)
    if client is None:
        api_key = provider_api_key(provider_name)
        if api_key is None and not _is_local(provider_name):
            raise NoApiKeyError(
                f"No API key stored for {provider_name}. Add one in Settings, "
                "or choose a local provider. The app works fully without AI."
            )
        if provider.api_type == "anthropic":
            client = AnthropicClient(api_key or "", provider.base_url)
            return Planner(provider, client, tier=tier, model=config.default_model or None)
        from openai import OpenAI

        client = OpenAI(
            api_key=api_key or "not-needed",
            base_url=provider.effective_base_url(),
        )
    return Planner(provider, client, tier=tier, model=config.default_model or None)


def _model_for(config: Config, provider_name: str) -> str:
    if config.default_model:
        return config.default_model
    try:
        models = get_provider(provider_name).models
    except KeyError:
        return ""
    return models[0] if models else ""


def plan_and_record(
    config: Config,
    dataset: Dataset,
    prompt: str,
    client: Any = None,
) -> PlanOutcome:
    """Call the planner and account for the egress.

    The payload size is the plan context plus the prompt, which is exactly what
    ``Planner._build_payload`` sends. Nothing structural is included: the context
    is schema-only by construction (``build_context``).
    """
    from rdkitai.ai.egress import BYTES_SENT
    from rdkitai.ai.planner import build_context

    planner = build_planner(config, client=client)
    provider_name = planner.provider.name
    model = _model_for(config, provider_name)
    context = build_context(dataset, tier=planner.tier)
    payload_size = len(planner._build_payload(prompt, context).encode("utf-8"))

    try:
        plan = planner.plan_with_context(prompt, context)
    except Exception as exc:
        # Count only what the provider accepted (B8). A refused or failed call is
        # still recorded, so the audit trail shows the attempt.
        log_event(
            "egress_failed",
            planner.tier.value,
            False,
            {"provider": provider_name, "model": model, "error": type(exc).__name__},
        )
        raise

    # The provider accepted the payload: it has left the machine. Count it now.
    BYTES_SENT.add(payload_size)
    log_event(
        "egress_plan",
        planner.tier.value,
        True,
        {
            "provider": provider_name,
            "model": model,
            "bytes": payload_size,
            "steps": len(plan.get("steps", [])),
        },
    )
    return PlanOutcome(
        plan=plan,
        bytes_sent=payload_size,
        provider=provider_name,
        model=model,
        tier=planner.tier.value,
    )


def execute_plan(
    dataset: Dataset,
    plan: dict[str, Any],
    runner: Callable[[str, dict[str, Any]], Any] | None = None,
) -> list[str]:
    """Execute an approved plan step by step; return the ops that ran.

    *runner* defaults to ``REGISTRY.execute``; the GUI passes its own so each
    step gets one undo snapshot and the UI stays responsive.
    """
    if runner is None:
        from rdkitai.engine.registry import REGISTRY

        def runner(name: str, params: dict[str, Any]) -> Any:
            return REGISTRY.execute(name, dataset, params)

    ran: list[str] = []
    for step in plan.get("steps", []) or []:
        name = step.get("op")
        params = step.get("params") or {}
        if not isinstance(name, str) or not name:
            raise PlannerError("plan step is missing an op name")
        runner(name, params)
        ran.append(name)
    return ran
