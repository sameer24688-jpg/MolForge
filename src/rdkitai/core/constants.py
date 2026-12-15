"""Application-wide constants."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Application identity
# ---------------------------------------------------------------------------
APP_NAME = "MolForge"
APP_VERSION = "0.1.0"
APP_AUTHOR = "MolForge contributors"

# ---------------------------------------------------------------------------
# Supported formats
# ---------------------------------------------------------------------------
INPUT_FORMATS = {"smi", "txt", "mol", "sdf", "csv", "tsv", "cdxml", "cdx"}
OUTPUT_FORMATS = {"smi", "sdf", "csv", "tsv", "png", "svg"}

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_SMILES_COLUMN = "SMILES"
DEFAULT_MAX_ROWS = 100_000_000
DEFAULT_BATCH_SIZE = 10_000

# ---------------------------------------------------------------------------
# Privacy
# ---------------------------------------------------------------------------
PRIVACY_TIERS = ("strict", "redacted", "local_only")

# ---------------------------------------------------------------------------
# AI constraints
# ---------------------------------------------------------------------------
MAX_AI_COMMANDS = 10  # maximum steps in an AI-generated plan
MAX_CONTEXT_ROWS = 20  # stats rows shown to the AI (never cell values)
