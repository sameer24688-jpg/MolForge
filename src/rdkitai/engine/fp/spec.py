"""FingerprintSpec: a versioned, hashable description of a fingerprint.

Canonical ECFP4-2048 is ``family=morgan, radius=2, n_bits=2048,
count=False, sparse=False, use_chirality=False, use_features=False``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

LIBRARY_VERSION = "1"

FAMILIES = ("morgan", "rdkit", "atompair", "torsion", "maccs")

PRESETS: dict[str, dict] = {
    "ECFP4-2048": {"family": "morgan", "radius": 2, "n_bits": 2048},
    "ECFP6-2048": {"family": "morgan", "radius": 3, "n_bits": 2048},
    "FCFP4-2048": {"family": "morgan", "radius": 2, "n_bits": 2048, "use_features": True},
    "RDKit-2048": {"family": "rdkit", "n_bits": 2048},
    "MACCS": {"family": "maccs", "n_bits": 167},
}


@dataclass(frozen=True)
class FingerprintSpec:
    """A fully-specified fingerprint configuration."""

    family: str = "morgan"
    radius: int = 2
    n_bits: int = 2048
    count: bool = False
    sparse: bool = False
    use_chirality: bool = False
    use_features: bool = False
    library_version: str = LIBRARY_VERSION

    def __post_init__(self) -> None:
        if self.family == "ecfp":
            object.__setattr__(self, "family", "morgan")
        if self.family not in FAMILIES:
            raise ValueError(f"unknown fingerprint family {self.family!r}")
        if not 1 <= self.radius <= 6:
            raise ValueError(f"radius {self.radius} outside [1, 6]")
        if not 64 <= self.n_bits <= 1_048_576:
            raise ValueError(f"n_bits {self.n_bits} outside [64, 1048576]")
        if self.family == "maccs" and (self.count or self.sparse or self.use_features):
            raise ValueError("MACCS does not support count/sparse/feature variants")

    def to_dict(self) -> dict:
        return {
            "family": self.family,
            "radius": self.radius,
            "n_bits": self.n_bits,
            "count": self.count,
            "sparse": self.sparse,
            "use_chirality": self.use_chirality,
            "use_features": self.use_features,
            "library_version": self.library_version,
        }

    def to_tuple(self) -> tuple:
        return (
            self.family,
            self.radius,
            self.n_bits,
            self.count,
            self.sparse,
            self.use_chirality,
            self.use_features,
            self.library_version,
        )

    def hash(self) -> str:
        """Stable sha256 over the canonical spec tuple."""
        canonical = json.dumps(self.to_tuple(), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, d: dict) -> FingerprintSpec:
        import dataclasses

        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})

    @classmethod
    def from_preset(cls, preset: str) -> FingerprintSpec:
        try:
            base = PRESETS[preset]
        except KeyError as exc:
            raise ValueError(f"unknown fingerprint preset {preset!r}") from exc
        return cls(**base)
