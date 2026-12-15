"""Application configuration — persisted to disk.

Configuration is stored as JSON in ``~/.rdkitai/config.json``.
No API keys are ever stored here; those go to the system keyring.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from rdkitai.core.constants import PRIVACY_TIERS

_CONFIG_PATH = Path.home() / ".rdkitai" / "config.json"


@dataclass
class Config:
    """Mutable configuration with JSON persistence."""

    privacy_tier: str = "strict"
    default_provider: str = ""
    default_model: str = ""
    # Hard ceiling on input rows (RowLimitExceededError above it unless the caller
    # overrides). Large inputs load through the out-of-core store (store.py).
    max_rows: int = 100_000_000
    # Butina clustering is O(n^2) in memory and time (a Python list of
    # ~n^2/2 distances): at 50_000 rows that is ~1.25e9 floats (~10+ GB).
    # 5_000 rows (~12.5e6 floats, ~1-3 min on 8 cores) is the safe default.
    cluster_max_rows: int = 5_000
    # P2.2 — chunked execution. 1 is deterministic and the default; the GUI
    # may raise n_jobs explicitly. chunk_size bounds cancellation latency.
    n_jobs: int = 1
    chunk_size: int = 2_000
    # P2.1 — bounded LRU of parsed molecules (rows currently in view).
    mol_cache_size: int = 512
    # P6.1/P6.4 — out-of-core threshold, chunk size and thumbnail guardrail.
    # Above in_memory_row_limit a load switches to the chunked Parquet store;
    # above thumbnails_max_rows structure previews are disabled (with a warning).
    in_memory_row_limit: int = 250_000
    store_chunk_rows: int = 50_000
    thumbnails_max_rows: int = 500_000
    # P8.3 - molecules above this atom count are recorded as load failures
    # instead of being parsed. RDKit's SMILES writer recurses per atom, so a
    # ~3 000-atom chain already overflows the C++ stack (a hard process crash,
    # not an exception) on Windows.
    max_molecule_atoms: int = 2_000
    # P7.1/P7.3 — similarity backend routing and device choice.
    index_row_threshold: int = 250_000
    device: str = "auto"
    # Compute-pool width for the Streamlit workbench (0 = auto = cores − 1).
    gui_n_jobs: int = 0
    job_warn_minutes: int = 30
    pool_max_tasks: int = 2_000
    ui_debug: bool = False
    # P2.4 — undo memory budget and spill cache policy.
    undo_bytes_limit: int = 2_000_000_000
    undo_cache_max_gb: float = 5.0
    keep_undo_cache: bool = False
    # P3.5 — opt-in local usage telemetry (op names + timings only, never
    # structures). Off by default; nothing is ever uploaded.
    usage_telemetry: bool = False
    # P2.7 — what a molecule transform does to derived columns: mark them
    # stale (visible badge + export warning) or re-run their recorded op.
    lineage_on_transform: str = "invalidate"
    log_level: str = "INFO"
    theme: str = "light"

    def __post_init__(self) -> None:
        if self.privacy_tier not in PRIVACY_TIERS:
            raise ValueError(
                f"privacy_tier must be one of {PRIVACY_TIERS}, got {self.privacy_tier!r}"
            )
        if self.lineage_on_transform not in ("invalidate", "recompute"):
            raise ValueError(
                "lineage_on_transform must be 'invalidate' or 'recompute', "
                f"got {self.lineage_on_transform!r}"
            )
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError(
                f"device must be 'auto', 'cpu' or 'cuda', got {self.device!r}"
            )
        if self.theme not in ("light", "dark"):
            raise ValueError(f"theme must be 'light' or 'dark', got {self.theme!r}")
        if self.max_molecule_atoms < 1:
            raise ValueError(
                f"max_molecule_atoms must be positive, got {self.max_molecule_atoms!r}"
            )
        if self.gui_n_jobs < 0:
            raise ValueError(f"gui_n_jobs must be >= 0, got {self.gui_n_jobs!r}")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: Path | None = None) -> None:
        """Write config to *path* (default ``~/.rdkitai/config.json``)."""
        target = path or _CONFIG_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        """Read config from *path*; return defaults if the file is missing."""
        target = path or _CONFIG_PATH
        if not target.exists():
            return cls()
        raw = json.loads(target.read_text(encoding="utf-8"))
        # Drop unknown keys so forward-compatible
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in known})


# Module-level singleton — reload with Config.load() to pick up disk changes
_app_config = Config()


def get_config() -> Config:
    """Return the current in-memory configuration."""
    return _app_config


def reload_config(path: Path | None = None) -> Config:
    """Re-read configuration from disk."""
    global _app_config
    _app_config = Config.load(path)
    return _app_config


def force_cpu(cfg: Config | None = None) -> list[str]:
    """Force ``device="cpu"`` for the workbench. Returns human notices.

    The CLI keeps its own ``device`` behaviour; only the app entry calls this
    before the UI starts.
    """
    target = cfg or get_config()
    notices: list[str] = []
    if target.device != "cpu":
        notices.append(
            f"CPU-only build; device={target.device!r} was coerced to 'cpu'"
        )
        target.device = "cpu"
    return notices


def resolve_gui_n_jobs(cfg: Config | None = None) -> int:
    """Workbench compute-pool size: ``gui_n_jobs`` or cores−1 (min 1)."""
    import os

    target = cfg or get_config()
    configured = int(getattr(target, "gui_n_jobs", 0) or 0)
    cores = max(1, os.cpu_count() or 1)
    if configured > 0:
        return max(1, min(configured, cores))
    return max(1, cores - 1)
