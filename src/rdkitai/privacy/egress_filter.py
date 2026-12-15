"""Egress filter — the last line of defence before any data leaves the machine.

Every outgoing payload (HTTP body, streamed chunk, event) must pass through
``sanitize_payload()``.  If the privacy tier forbids the detected content,
an ``EgressViolation`` is raised and logged to the audit trail.
"""

from __future__ import annotations

from rdkitai.privacy.policy import PrivacyTier
from rdkitai.privacy.redaction import contains_any_structure, find_structural_hits


class EgressViolation(RuntimeError):  # noqa: N818 — intentional, per BUILD_PLAN
    """Raised when a payload would leak forbidden structural data."""


def sanitize_payload(payload: str, tier: PrivacyTier) -> str:
    """Check *payload* against *tier* and return sanitised text.

    STRICT:
        Any detected structural content → ``EgressViolation`` raised.

    REDACTED:
        Structural content is allowed only as Murcko scaffolds (which must
        have been computed separately and explicitly marked).

    LOCAL_ONLY:
        No network egress — this function should never be called.

    Returns:
        The payload unchanged if it passes; raises ``EgressViolation`` otherwise.
    """
    if tier == PrivacyTier.STRICT:
        if contains_any_structure(payload):
            hits = find_structural_hits(payload)
            raise EgressViolation(
                f"STRICT tier forbids structural data in egress payload. "
                f"Detected {len(hits)} hit(s): {hits[:5]}"
            )
        return payload

    if tier == PrivacyTier.REDACTED:
        # In REDACTED mode, scaffolds pre-marked as "safe" are allowed
        if payload.startswith("[SCOPE:scaffold]"):
            return payload
        if contains_any_structure(payload):
            hits = find_structural_hits(payload)
            raise EgressViolation(
                f"REDACTED tier forbids full structures in egress payload. "
                f"Detected {len(hits)} hit(s): {hits[:5]}. "
                f"Use Murcko scaffolds with the [SCOPE:scaffold] prefix instead."
            )
        return payload

    if tier == PrivacyTier.LOCAL_ONLY:
        raise EgressViolation("LOCAL_ONLY tier forbids all network egress.")

    return payload  # pragma: no cover — all PrivacyTier values handled above


def assert_clean(payload: str, tier: PrivacyTier) -> None:
    """Assert *payload* is clean for *tier*; raise ``EgressViolation`` if not.

    Convenience wrapper that calls ``sanitize_payload()`` and discards the result.
    """
    sanitize_payload(payload, tier)
