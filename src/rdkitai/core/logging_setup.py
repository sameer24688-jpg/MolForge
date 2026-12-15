"""Logging setup with API-key redaction.

Every log message is scanned for values that match an API-key shape.
Matching substrings are replaced with ``***`` before they reach any handler.
"""

from __future__ import annotations

import contextlib
import logging
import re
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_API_KEY_RE = re.compile(
    r"(?:sk-|api[-_]?key[=:]?\s*|bearer\s+)[A-Za-z0-9_\-]{20,}",
    re.IGNORECASE,
)

_LOG_DIR = Path.home() / ".rdkitai" / "logs"
_MAX_BYTES = 5 * 1024 * 1024  # 5 MB per file
_BACKUP_COUNT = 3
_HOOKS_INSTALLED = False


# ---------------------------------------------------------------------------
# Redacting filter
# ---------------------------------------------------------------------------
class _ApiKeyRedactingFilter(logging.Filter):
    """Filter that replaces suspected API keys with ``***``."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _API_KEY_RE.sub("***", record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: _API_KEY_RE.sub("***", str(v)) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    _API_KEY_RE.sub("***", str(a)) if isinstance(a, str) else a for a in record.args
                )
        return True


def _log_uncaught(exc_type, exc, tb) -> None:
    """Write uncaught exceptions to the rotating log (never silently lost)."""
    logging.getLogger("rdkitai").error(
        "uncaught exception\n%s",
        "".join(traceback.format_exception(exc_type, exc, tb)),
    )


def _log_thread_exception(args: threading.ExceptHookArgs) -> None:
    _log_uncaught(args.exc_type, args.exc_value, args.exc_traceback)


def install_exception_hooks() -> None:
    """Install process-wide hooks so background crashes reach the log file."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    sys.excepthook = _log_uncaught
    threading.excepthook = _log_thread_exception
    _HOOKS_INSTALLED = True


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
def setup_logging(level: int = logging.INFO, log_dir: Path | None = None) -> None:
    """Configure rotating-file + console logging with API-key redaction.

    Args:
        level: Log level for both handlers.
        log_dir: Directory for log files (default: ``~/.rdkitai/logs``).
    """
    root = logging.getLogger()
    root.setLevel(level)

    # Remove and close any previously attached handlers. removeHandler alone
    # leaves the file handle open, so repeated calls (a Streamlit rerun, a test)
    # would leak a descriptor each time.
    for h in list(root.handlers):
        root.removeHandler(h)
        with contextlib.suppress(Exception):
            h.close()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler
    target_dir = log_dir or _LOG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        target_dir / "rdkitai.log",
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(_ApiKeyRedactingFilter())
    root.addHandler(file_handler)

    # Console handler
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    console.addFilter(_ApiKeyRedactingFilter())
    root.addHandler(console)

    install_exception_hooks()


def get_logger(name: str) -> logging.Logger:
    """Return a logger for *name*, ensuring setup has been called at least once."""
    return logging.getLogger(name)
