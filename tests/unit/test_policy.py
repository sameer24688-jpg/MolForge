"""Tests for privacy.policy."""

from __future__ import annotations

from rdkitai.privacy.policy import PrivacyTier, allows_network, allows_scaffolds, allows_structures


class TestPrivacyTier:
    def test_default_is_strict(self):
        """STRICT is the default tier."""
        assert PrivacyTier.STRICT.value == "strict"

    def test_three_tiers_exist(self):
        """All three tiers are defined."""
        members = {t.value for t in PrivacyTier}
        assert members == {"strict", "redacted", "local_only"}


class TestAllowsStructures:
    def test_strict_disallows_structures(self):
        assert allows_structures(PrivacyTier.STRICT) is False

    def test_redacted_disallows_structures(self):
        assert allows_structures(PrivacyTier.REDACTED) is False

    def test_local_only_allows_structures(self):
        assert allows_structures(PrivacyTier.LOCAL_ONLY) is True


class TestAllowsScaffolds:
    def test_strict_disallows_scaffolds(self):
        assert allows_scaffolds(PrivacyTier.STRICT) is False

    def test_redacted_allows_scaffolds(self):
        assert allows_scaffolds(PrivacyTier.REDACTED) is True

    def test_local_only_allows_scaffolds(self):
        assert allows_scaffolds(PrivacyTier.LOCAL_ONLY) is True


class TestAllowsNetwork:
    def test_strict_allows_network(self):
        assert allows_network(PrivacyTier.STRICT) is True

    def test_redacted_allows_network(self):
        assert allows_network(PrivacyTier.REDACTED) is True

    def test_local_only_disallows_network(self):
        assert allows_network(PrivacyTier.LOCAL_ONLY) is False
