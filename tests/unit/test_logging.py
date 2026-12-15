"""Tests for core.logging_setup — API-key redaction."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from rdkitai.core.logging_setup import setup_logging


def test_api_key_never_appears_in_log_file():
    """A planted fake key must never appear in the log output."""
    log_dir = Path(tempfile.mkdtemp())
    try:
        setup_logging(level=logging.DEBUG, log_dir=log_dir)
        logger = logging.getLogger("test_redaction")

        fake_key = "sk-this-is-a-very-long-fake-api-key-12345"
        logger.info("Testing with key: %s", fake_key)
        logger.info("Another message with api_key=sk-anotherfakekeyhereabcdef123456")
        logger.info("Bearer sk-yetanotherlongfaketokenforbearertesting")
        logger.info("Normal message without any key at all")

        # Force handlers to flush
        for h in logging.getLogger().handlers:
            h.flush()

        log_path = log_dir / "rdkitai.log"
        assert log_path.exists(), "Log file was not created"

        content = log_path.read_text(encoding="utf-8")
        assert "sk-" not in content, "Suspected API key found in log file!"
        assert "anotherfakekey" not in content, "Nested key not redacted!"
        assert "yetanotherlongfaketoken" not in content, "Bearer token not redacted!"
        assert "Normal message" in content, "Non-key message was wrongly stripped"

    finally:
        # Cleanup
        for h in logging.getLogger().handlers[:]:
            h.close()
            logging.getLogger().removeHandler(h)
        if log_path := log_dir / "rdkitai.log":
            log_path.unlink(missing_ok=True)
        log_dir.rmdir()


def test_repeated_setup_closes_the_previous_file_handler():
    """Re-entry must close the old file handler, not leak its descriptor."""
    log_dir = Path(tempfile.mkdtemp())
    try:
        setup_logging(log_dir=log_dir)
        first = [h for h in logging.getLogger().handlers if isinstance(h, logging.FileHandler)]
        assert first
        setup_logging(log_dir=log_dir)
        assert all(h.stream is None for h in first), "the old file handler was left open"
    finally:
        for h in logging.getLogger().handlers[:]:
            h.close()
            logging.getLogger().removeHandler(h)
        for path in log_dir.glob("*"):
            path.unlink(missing_ok=True)
        log_dir.rmdir()
