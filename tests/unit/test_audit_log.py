"""Tests for privacy.audit_log."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rdkitai.privacy.audit_log import count_blocked, get_audit_trail, log_event


def test_log_event_writes_jsonl():
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "audit.jsonl"
        log_event("egress_check", "strict", True, {"size": 100}, log_path=log_path)
        log_event("egress_blocked", "strict", False, {"reason": "SMILES"}, log_path=log_path)

        trail = get_audit_trail(log_path)
        assert len(trail) == 2
        assert trail[0]["event"] == "egress_check"
        assert trail[0]["allowed"] is True
        assert trail[1]["event"] == "egress_blocked"
        assert trail[1]["allowed"] is False
        assert trail[1]["details"]["reason"] == "SMILES"


def test_get_audit_trail_handles_missing_file():
    trail = get_audit_trail(Path("/nonexistent/audit.jsonl"))
    assert trail == []


def test_count_blocked():
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "audit.jsonl"
        log_event("a", "strict", True, log_path=log_path)
        log_event("b", "strict", False, log_path=log_path)
        log_event("c", "strict", False, log_path=log_path)
        log_event("d", "strict", True, log_path=log_path)
        assert count_blocked(log_path) == 2


def test_log_has_timestamp_and_iso():
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "audit.jsonl"
        log_event("test", "redacted", True, log_path=log_path)
        trail = get_audit_trail(log_path)
        assert "timestamp" in trail[0]
        assert "iso" in trail[0]
        assert isinstance(trail[0]["timestamp"], float)


def test_log_details_defaults_to_empty_dict():
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "audit.jsonl"
        log_event("test", "strict", True, log_path=log_path)
        trail = get_audit_trail(log_path)
        assert trail[0]["details"] == {}
