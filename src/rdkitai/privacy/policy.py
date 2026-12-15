"""Privacy tier definitions and policy decisions.

The privacy tier controls what information may leave the local machine.
It is the most important security control in MolForge — it must be set
*before* any network-capable code is loaded.
"""

from __future__ import annotations

import enum


class PrivacyTier(enum.Enum):
    """Privacy levels for AI interactions.

    STRICT (default):
        No structural data ever leaves the machine. Only column names,
        row counts, and aggregate statistics are sent to the provider.

    REDACTED:
        Murcko scaffolds may be sent after explicit per-request approval.
        Full structures are never sent.

    LOCAL_ONLY:
        Nothing leaves the machine at all — requires a local model
        (Ollama / llama.cpp). The safest tier.
    """

    STRICT = "strict"
    REDACTED = "redacted"
    LOCAL_ONLY = "local_only"


def allows_structures(tier: PrivacyTier) -> bool:
    """Return ``True`` if *tier* permits structural data to be sent."""
    return tier == PrivacyTier.LOCAL_ONLY  # local-only may handle structures internally


def allows_scaffolds(tier: PrivacyTier) -> bool:
    """Return ``True`` if *tier* permits Murcko scaffold transmission."""
    return tier in (PrivacyTier.REDACTED, PrivacyTier.LOCAL_ONLY)


def allows_network(tier: PrivacyTier) -> bool:
    """Return ``True`` if *tier* permits any network requests."""
    return tier in (PrivacyTier.STRICT, PrivacyTier.REDACTED)
