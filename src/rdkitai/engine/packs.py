"""Property packs — named groups of operations, fingerprints and filters.

Packs resolve to explicit operation names (or fingerprint presets). They are
introspection-only: executing a pack is done member-by-member, and every
member must resolve to a registered operation or fingerprint preset.
"""

from __future__ import annotations

from rdkitai.engine.registry import REGISTRY

#: Core descriptors — 12 at this phase (LogD_pH7.4 joined in P1.8).
CORE_DESCRIPTORS: tuple[str, ...] = (
    "compute_mw",
    "compute_logp",
    "compute_tpsa",
    "compute_hbd",
    "compute_hba",
    "compute_rotatablebonds",
    "compute_qed",
    "compute_fsp3",
    "compute_ringcount",
    "compute_formula",
    "compute_murckoscaffold",
    "compute_logd",
)

#: Core fingerprints — the one preset every workflow may assume (P3.3).
CORE_FINGERPRINTS: tuple[str, ...] = ("ECFP4-2048",)

#: Core filters — the routine triage set.
CORE_FILTERS: tuple[str, ...] = ("filter_lipinski", "filter_veber", "filter_pains")


def core() -> list[str]:
    """Return the core descriptor operation names."""
    return list(CORE_DESCRIPTORS)


def extended() -> list[str]:
    """Return every individual descriptor operation (all ``compute_*``)."""
    names = []
    for category, ops in REGISTRY.categories().items():
        if category == "descriptors":
            names.extend(ops)
    return sorted(n for n in names if n.startswith("compute_") and n != "compute_properties")


def custom(names: list[str]) -> list[str]:
    """Validate and return an arbitrary subset of registered operations."""
    for name in names:
        if name not in REGISTRY:
            raise KeyError(f"{name!r} is not a registered operation")
    return list(names)


def fingerprints() -> list[str]:
    """Return the core fingerprint preset names."""
    return list(CORE_FINGERPRINTS)


def core_filters() -> list[str]:
    """Return the routine filter operations (Lipinski, Veber, PAINS)."""
    return list(CORE_FILTERS)


def extended_filters() -> list[str]:
    """Return the 12 industrial rule-set filters (P1.2)."""
    from rdkitai.engine.filters import ALL_RULE_SETS

    return [f"filter_{name}" for name in ALL_RULE_SETS]


def resolve(pack_name: str) -> list[str]:
    """Resolve a named pack to its members (op names or fingerprint presets)."""
    if pack_name == "core":
        return core()
    if pack_name == "extended":
        return extended()
    if pack_name == "fingerprints":
        return fingerprints()
    if pack_name == "core_filters":
        return core_filters()
    if pack_name == "extended_filters":
        return extended_filters()
    raise KeyError(f"unknown pack {pack_name!r}")
