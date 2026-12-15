"""Tests for privacy.egress_filter."""

from __future__ import annotations

import pytest

from rdkitai.privacy.egress_filter import EgressViolation, assert_clean, sanitize_payload
from rdkitai.privacy.policy import PrivacyTier


class TestStrictSanitize:
    def test_clean_text_passes(self):
        result = sanitize_payload(
            "Dataset has 500 rows and 12 columns. Filtered by MW > 200.",
            PrivacyTier.STRICT,
        )
        assert "500 rows" in result

    def test_smiles_raises(self):
        with pytest.raises(EgressViolation, match="STRICT tier"):
            sanitize_payload("CC(=O)Oc1ccccc1C(=O)O", PrivacyTier.STRICT)

    def test_inchi_raises(self):
        with pytest.raises(EgressViolation):
            sanitize_payload(
                "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",
                PrivacyTier.STRICT,
            )

    def test_inchikey_raises(self):
        with pytest.raises(EgressViolation):
            sanitize_payload(
                "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                PrivacyTier.STRICT,
            )

    def test_cdxml_raises(self):
        with pytest.raises(EgressViolation):
            sanitize_payload("<CDXML><page></page></CDXML>", PrivacyTier.STRICT)


class TestRedactedSanitize:
    def test_scaffold_passes(self):
        result = sanitize_payload(
            "[SCOPE:scaffold] c1ccccc1",
            PrivacyTier.REDACTED,
        )
        assert "c1ccccc1" in result

    def test_full_smiles_raises(self):
        with pytest.raises(EgressViolation, match="REDACTED"):
            sanitize_payload(
                "CC(=O)Oc1ccccc1C(=O)O",
                PrivacyTier.REDACTED,
            )

    def test_clean_text_passes(self):
        result = sanitize_payload(
            "Summary: 500 compounds, average MW 350.",
            PrivacyTier.REDACTED,
        )
        assert "500 compounds" in result

    def test_empty_string_passes(self):
        result = sanitize_payload("", PrivacyTier.REDACTED)
        assert result == ""


class TestLocalOnlySanitize:
    def test_always_raises(self):
        with pytest.raises(EgressViolation, match="LOCAL_ONLY"):
            sanitize_payload("anything at all", PrivacyTier.LOCAL_ONLY)


class TestAssertClean:
    def test_clean_passes(self):
        assert_clean("Safe text for egress.", PrivacyTier.STRICT)

    def test_dirty_raises(self):
        with pytest.raises(EgressViolation):
            assert_clean("CC(=O)Oc1ccccc1C(=O)O", PrivacyTier.STRICT)
