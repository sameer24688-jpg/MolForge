"""Shared filter mask functions (plan-gui G4.1).

The live Filter panel and the committed ``filter_*`` pipeline operations share
these functions, so "what you saw is what was recorded" holds by construction
(U5). Every function is pure: it takes an array-like of column values (or a
SMILES list) and returns a ``numpy.ndarray[bool]`` aligned to the rows, with no
Qt and no mutation of the dataset.

Semantics (documented per function):

- ``invert`` flips only the *match* decision, never the missing-value handling.
- Missing values (``None`` / ``NaN``) never match ``allowed``, ``keys`` or a
  text pattern, so an inverted category/text/keys filter keeps missing rows
  (they are "not in the set"). ``numeric_range_mask`` is the exception: it has
  an explicit ``keep_missing`` switch because a range slider needs to show a
  red bar when data is missing and the committed op records that choice.

The substructure and similarity functions touch RDKit and must run on a worker
thread, never the UI thread (G-I1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

TextMode = Literal["contains", "exact", "regex"]

#: Filter kind -> committed operation name (U5).
_KIND_OPS = {
    "numeric_range": "filter_numeric_range",
    "category": "filter_category",
    "text": "filter_text",
    "keys": "filter_keys",
    "substructure": "filter_substructure",
    "similarity": "filter_similarity",
}

#: Kinds whose committed op takes a ``column`` parameter.
_COLUMN_KINDS = frozenset({"numeric_range", "category", "text", "keys"})

#: Kinds whose committed op accepts an ``invert`` parameter (G4.2).
_INVERTIBLE_KINDS = frozenset({"numeric_range", "category", "text"})


class FilterSpecError(ValueError):
    """Raised when a filter specification is invalid or un-committable."""


def _series(values: Any) -> pd.Series:  # noqa: F821 - pandas is imported below
    import pandas as pd

    if isinstance(values, pd.Series):
        return values.reset_index(drop=True)
    return pd.Series(list(values))


def numeric_range_mask(
    values: Any,
    lo: float | None = None,
    hi: float | None = None,
    *,
    invert: bool = False,
    keep_missing: bool = False,
) -> np.ndarray:
    """Keep rows whose numeric value is within ``[lo, hi]``.

    Missing values are excluded unless ``keep_missing`` is set; ``invert``
    keeps rows *outside* the range and never changes the missing-value policy.
    """
    import pandas as pd

    series = pd.to_numeric(_series(values), errors="coerce")
    missing = series.isna()
    if lo is None and hi is None:
        in_range = pd.Series(True, index=series.index)
    else:
        in_range = pd.Series(True, index=series.index)
        if lo is not None:
            in_range &= series >= lo
        if hi is not None:
            in_range &= series <= hi
    mask = in_range.copy()
    if invert:
        mask = ~mask
    mask[missing] = keep_missing
    return mask.to_numpy(dtype=bool)


def category_mask(values: Any, allowed: set | Any, *, invert: bool = False) -> np.ndarray:
    """Keep rows whose value is in ``allowed``.

    Missing values are never in ``allowed``, so ``invert`` keeps them.
    """
    allowed_set = set(allowed)
    series = _series(values)
    mask = series.map(lambda value: value in allowed_set)
    if invert:
        mask = ~mask
    return mask.to_numpy(dtype=bool)


def text_mask(
    values: Any,
    pattern: str,
    *,
    mode: TextMode = "contains",
    case: bool = False,
    invert: bool = False,
) -> np.ndarray:
    """Keep rows whose string value matches ``pattern``.

    ``case=False`` means case-insensitive. ``mode`` is one of ``contains``,
    ``exact`` or ``regex`` (compiled once; an invalid regex raises
    :class:`FilterSpecError`). Missing values never match.
    """
    if mode not in ("contains", "exact", "regex"):
        raise FilterSpecError(f"unknown text mode {mode!r}")

    flags = 0 if case else re.IGNORECASE
    compiled: re.Pattern | None = None
    if mode == "regex":
        try:
            compiled = re.compile(pattern, flags)
        except re.error as exc:
            raise FilterSpecError(f"invalid regex {pattern!r}: {exc}") from exc

    needle = pattern if case else str(pattern).lower()

    def hit(value: Any) -> bool:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return False
        text = str(value)
        if mode == "exact":
            return (text == needle) if case else (text.lower() == needle)
        if mode == "regex":
            return bool(compiled.search(text))
        return (needle in text) if case else (needle in text.lower())

    mask = _series(values).map(hit)
    if invert:
        mask = ~mask
    return mask.to_numpy(dtype=bool)


def keys_mask(values: Any, keys: set | Any) -> np.ndarray:
    """Keep rows whose key value is in ``keys`` (no invert — the committed
    ``filter_keys`` op has no invert parameter)."""
    keys_set = set(keys)
    return _series(values).map(lambda value: value in keys_set).to_numpy(dtype=bool)


def substructure_mask(smiles: Any, smarts: str, *, invert: bool = False) -> np.ndarray:
    """Keep rows whose molecule matches a SMARTS pattern (RDKit, worker-only)."""
    from rdkit import Chem

    from rdkitai.engine.molecules import mol_from_smiles

    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:
        raise FilterSpecError(f"invalid SMARTS pattern {smarts!r}")
    out = np.zeros(len(smiles), dtype=bool)
    for index, smile in enumerate(smiles):
        mol = mol_from_smiles(smile)
        out[index] = mol is not None and mol.HasSubstructMatch(pattern)
    if invert:
        out = ~out
    return out


def coerce_fingerprint_spec(spec: Any) -> FingerprintSpec:  # noqa: F821
    """Return a :class:`FingerprintSpec` from a preset name, dict or spec."""
    from rdkitai.engine.fp.spec import FingerprintSpec

    if isinstance(spec, FingerprintSpec):
        return spec
    if isinstance(spec, str):
        return FingerprintSpec.from_preset(spec)
    if isinstance(spec, dict):
        if spec.get("preset"):
            return FingerprintSpec.from_preset(spec["preset"])
        return FingerprintSpec(
            family=spec.get("family", "morgan"),
            radius=spec.get("radius", 2),
            n_bits=spec.get("n_bits", 2048),
            count=spec.get("count", False),
            sparse=spec.get("sparse", False),
            use_chirality=spec.get("use_chirality", False),
            use_features=spec.get("use_features", False),
        )
    raise FilterSpecError(f"unsupported fingerprint spec {spec!r}")


def _local_similarities(smiles: list, spec, query_bits: list[int]) -> list[float]:
    """Brute-force Tanimoto against a locally computed fingerprint set.

    Used when no dataset fingerprint store handle is supplied (the live filter
    worker path), so the shared ``fp_store`` is never mutated off the UI thread.
    """
    from rdkitai.engine.fp.backends import rdkit_cpu

    rows = rdkit_cpu.compute_smiles(smiles, spec)
    query = set(query_bits)
    out: list[float] = []
    for indices, _values in rows:
        row = set(indices)
        inter = len(query & row)
        union = len(query) + len(row) - inter
        out.append(inter / union if union else 0.0)
    return out


def similarity_scores(
    smiles: list,
    query: str,
    spec: Any,
    *,
    dataset_uid: str | None = None,
    smiles_digest: str | None = None,
) -> tuple[list[float], Any]:
    """Similarity of every row to a query SMILES.

    With ``dataset_uid`` the fingerprints come from (and are cached in) the
    shared ``fp_store`` and the FPSim2/routing backends apply — the engine op
    path. Without it, a private brute-force set is computed (the live mask
    worker path). Unparseable rows score ``-1.0``.
    """
    from rdkit import Chem

    from rdkitai.engine.fp.backends import rdkit_cpu

    query_mol = Chem.MolFromSmiles(query)
    if query_mol is None:
        raise FilterSpecError(f"invalid query SMILES {query!r}")
    fingerprint_spec = coerce_fingerprint_spec(spec)
    query_bits = rdkit_cpu.fingerprint(query_mol, fingerprint_spec)[0]
    smiles = list(smiles)

    if dataset_uid is None:
        from rdkitai.engine.fp.routing import BackendChoice

        scores = _local_similarities(smiles, fingerprint_spec, query_bits)
        choice = BackendChoice(reason="brute force (live mask worker)")
    else:
        from rdkitai.engine.fp.routing import similarity_vector
        from rdkitai.engine.fp.store import fp_store, tanimoto_similarities

        if fp_store.get(dataset_uid, fingerprint_spec.hash()) is None:
            rows = rdkit_cpu.compute_smiles(smiles, fingerprint_spec)
            fp_store.put(dataset_uid, fingerprint_spec.hash(), rows)
        scores, choice = similarity_vector(
            smiles,
            fingerprint_spec,
            query,
            query_bits,
            dataset_uid=dataset_uid,
            smiles_digest=smiles_digest or "",
            brute_force=lambda: tanimoto_similarities(
                dataset_uid, fingerprint_spec.hash(), query_bits
            ),
        )

    from rdkitai.engine.molecules import mol_from_smiles

    scores = [
        score if mol_from_smiles(smile) is not None else -1.0
        for smile, score in zip(smiles, scores, strict=False)
    ]
    return scores, choice


def similarity_threshold(scores: Any, threshold: float, *, invert: bool = False) -> np.ndarray:
    """Pure threshold mask over a similarity score vector."""
    mask = np.asarray(scores, dtype=float) >= float(threshold)
    if invert:
        mask = ~mask
    return mask


def similarity_mask(
    smiles: list,
    query: str,
    threshold: float,
    spec: Any,
    *,
    dataset_uid: str | None = None,
    smiles_digest: str | None = None,
    invert: bool = False,
) -> np.ndarray:
    """Keep rows with Tanimoto similarity ``>= threshold`` to a query SMILES."""
    scores, _choice = similarity_scores(
        smiles, query, spec, dataset_uid=dataset_uid, smiles_digest=smiles_digest
    )
    return similarity_threshold(scores, threshold, invert=invert)


@dataclass(frozen=True)
class FilterSpec:
    """A live filter's declarative state, and how it becomes a committed op."""

    kind: str
    column: str | None
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    invert: bool = False

    def to_op(self) -> tuple[str, dict[str, Any]]:
        """Return ``(op_name, params)`` that reproduces this filter exactly.

        Fails closed (``FilterSpecError``) for a filter that has no committed
        equivalent — e.g. an inverted structure or key filter, whose op has no
        ``invert`` parameter (G4.2). ``None``-valued params (unbounded range
        ends) are omitted so the committed op treats them as absent.
        """
        op = _KIND_OPS.get(self.kind)
        if op is None:
            raise FilterSpecError(f"unknown filter kind {self.kind!r}")
        params = {key: value for key, value in self.params.items() if value is not None}
        if self.kind in _COLUMN_KINDS:
            if not self.column:
                raise FilterSpecError(f"filter kind {self.kind!r} needs a column")
            params["column"] = self.column
        if self.invert:
            if self.kind not in _INVERTIBLE_KINDS:
                raise FilterSpecError(
                    f"filter kind {self.kind!r} cannot be committed with invert=True"
                )
            params["invert"] = True
        return op, params

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form for view templates (G7.1)."""
        return {
            "kind": self.kind,
            "column": self.column,
            "params": dict(self.params),
            "enabled": self.enabled,
            "invert": self.invert,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FilterSpec:
        return cls(
            kind=str(data.get("kind", "")),
            column=data.get("column"),
            params=dict(data.get("params") or {}),
            enabled=bool(data.get("enabled", True)),
            invert=bool(data.get("invert", False)),
        )
