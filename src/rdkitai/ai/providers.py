"""AI provider registry.

Ported from PyMolAI's ``modules/pymol/ai/providers.py`` with all PyMOL
imports removed. Keeps the ``ProviderSpec`` shape and ``effective_base_url()``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderSpec:
    """Static description of one LLM provider."""

    name: str
    base_url: str
    api_type: str = "openai"  # openai | anthropic
    models: tuple[str, ...] = ()
    api_key_env: str = ""
    supports_zdr: bool = False  # OpenRouter zero-data-retention routing
    training_capable: bool = True

    def effective_base_url(self) -> str:
        """Return the effective base URL for OpenAI-compatible clients."""
        url = self.base_url.rstrip("/")
        if self.api_type == "openai" and not url.endswith("/v1"):
            return url + "/v1"
        return url


PROVIDERS: dict[str, ProviderSpec] = {
    "openrouter": ProviderSpec(
        name="openrouter",
        base_url="https://openrouter.ai/api",
        models=(
            "openai/gpt-4o-mini",
            "anthropic/claude-3.5-haiku",
            "deepseek/deepseek-chat",
            "meta-llama/llama-3.1-8b-instruct",
        ),
        api_key_env="OPENROUTER_API_KEY",
        supports_zdr=True,
    ),
    "openai": ProviderSpec(
        name="openai",
        base_url="https://api.openai.com",
        models=("gpt-4o-mini", "gpt-4o", "o1-mini"),
        api_key_env="OPENAI_API_KEY",
    ),
    "anthropic": ProviderSpec(
        name="anthropic",
        base_url="https://api.anthropic.com",
        api_type="anthropic",
        models=("claude-3-5-haiku-latest", "claude-3-5-sonnet-latest"),
        api_key_env="ANTHROPIC_API_KEY",
    ),
    "fireworks": ProviderSpec(
        name="fireworks",
        base_url="https://api.fireworks.ai/inference",
        models=("accounts/fireworks/models/llama-v3p1-8b-instruct",),
        api_key_env="FIREWORKS_API_KEY",
    ),
    "deepseek": ProviderSpec(
        name="deepseek",
        base_url="https://api.deepseek.com",
        models=("deepseek-chat", "deepseek-reasoner"),
        api_key_env="DEEPSEEK_API_KEY",
    ),
    "kimi": ProviderSpec(
        name="kimi",
        base_url="https://api.moonshot.cn",
        models=("moonshot-v1-8k", "moonshot-v1-32k"),
        api_key_env="MOONSHOT_API_KEY",
    ),
    "ollama": ProviderSpec(
        name="ollama",
        base_url="http://localhost:11434",
        models=("llama3.1", "qwen2.5"),
        api_key_env="",
        supports_zdr=False,
        training_capable=False,
    ),
}


def get_provider(name: str) -> ProviderSpec:
    try:
        return PROVIDERS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown provider {name!r}. Known: {sorted(PROVIDERS)}") from exc


def list_providers() -> list[str]:
    return sorted(PROVIDERS)
