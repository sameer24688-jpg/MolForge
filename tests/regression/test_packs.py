"""P1.6/P3.3 — packs resolve to registered operations and fingerprint specs."""

from __future__ import annotations

import pytest

from rdkitai.engine import REGISTRY, packs
from rdkitai.engine.fp.spec import FingerprintSpec

RULES = {
    "brenk",
    "nih",
    "gsk",
    "nibr",
    "pfizer",
    "oprea",
    "reos",
    "zinc",
    "surechembl",
    "rule_of_three",
    "rule_of_four",
    "rule_of_xu",
}


def test_core_returns_12_names():
    names = packs.core()
    assert len(names) == 12
    assert len(set(names)) == 12


def test_core_members_are_registered():
    for name in packs.core():
        assert name in REGISTRY, f"{name} is not a registered op"


def test_extended_all_registered():
    names = packs.extended()
    assert len(names) >= 39
    for name in names:
        assert name in REGISTRY
        assert name.startswith("compute_")


def test_custom_validates_subset():
    subset = packs.custom(["compute_mw", "compute_logp"])
    assert subset == ["compute_mw", "compute_logp"]


def test_custom_rejects_unknown():
    with pytest.raises(KeyError):
        packs.custom(["compute_mw", "not_an_op"])


def test_core_fingerprints_resolve_to_specs():
    assert packs.fingerprints() == ["ECFP4-2048"]
    for name in packs.fingerprints():
        spec = FingerprintSpec.from_preset(name)
        assert (spec.family, spec.radius, spec.n_bits) == ("morgan", 2, 2048)


def test_core_filters_are_registered():
    assert packs.core_filters() == ["filter_lipinski", "filter_veber", "filter_pains"]
    for name in packs.core_filters():
        assert name in REGISTRY


def test_extended_filters_are_the_twelve_rule_sets():
    names = packs.extended_filters()
    assert len(names) == 12
    assert {name.removeprefix("filter_") for name in names} == RULES
    for name in names:
        assert name in REGISTRY


def test_resolve_covers_every_pack():
    for pack_name in ("core", "extended", "fingerprints", "core_filters", "extended_filters"):
        assert packs.resolve(pack_name)


def test_resolve_rejects_unknown_pack():
    with pytest.raises(KeyError):
        packs.resolve("not_a_pack")
