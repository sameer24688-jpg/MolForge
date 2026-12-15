"""Library analysis: diversity picking and clustering.

All three operations require a populated fingerprint store and record the
``FingerprintSpec`` used. ``cluster_butina`` is O(n²) in memory and hard-capped
at ``config.cluster_max_rows``; ``cluster_leader`` (sphere exclusion) is the
large-library alternative.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rdkitai.engine.dataset import Dataset, Operation
from rdkitai.engine.ops_search import _ensure_fingerprints, _spec_from_params
from rdkitai.engine.registry import REGISTRY, Op, op_schema, param


def _intersection_size(a, b) -> int:
    """Sorted-array two-pointer intersection size (no allocation)."""
    i = j = 0
    n = 0
    while i < a.size and j < b.size:
        if a[i] == b[j]:
            n += 1
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return n


def _distance(csr, i: int, j: int) -> float:
    a = csr.indices[csr.indptr[i] : csr.indptr[i + 1]]
    b = csr.indices[csr.indptr[j] : csr.indptr[j + 1]]
    inter = _intersection_size(a, b)
    union = int(a.size + b.size - inter)
    return 1.0 - (inter / union if union else 0.0)


def _distinct_fingerprint_rows(csr) -> list[int]:
    """First row index of each distinct fingerprint, in row order.

    Two rows with identical bit sets are duplicates for diversity purposes.
    Empty fingerprints (unparseable molecules) are treated as one bucket, so a
    dataset of failed rows cannot yield more than one "representative".
    """
    seen: dict[bytes, int] = {}
    distinct: list[int] = []
    for i in range(csr.n_rows):
        key = csr.indices[csr.indptr[i] : csr.indptr[i + 1]].tobytes()
        if key not in seen:
            seen[key] = i
            distinct.append(i)
    return distinct


def _assign_cluster_column(
    ds: Dataset,
    clusters: list[tuple],
    column: str = "Cluster",
    *,
    op: str = "cluster",
    params: dict[str, Any] | None = None,
) -> None:
    ids = [-1] * len(ds)
    for cluster_id, members in enumerate(clusters):
        for member in members:
            ids[int(member)] = cluster_id
    ds.add_column(
        column,
        ids,
        record=False,
        derived_op=op,
        derived_params=dict(params or {}),
    )


def _record_spec(ds: Dataset, name: str, spec, **extra: Any) -> None:
    ds._history.append(
        Operation(
            name,
            {"fingerprint_spec": spec.to_dict(), "spec_hash": spec.hash(), **extra},
            len(ds),
            len(ds),
        )
    )


# ---------------------------------------------------------------------------
# diversity_pick (MaxMin greedy)
# ---------------------------------------------------------------------------
def op_diversity_pick(ds: Dataset, params: dict[str, Any]) -> Dataset:
    n = params["n"]
    if n is None or n < 1:
        raise ValueError(f"n must be >= 1, got {n!r}")
    spec = _spec_from_params(params)
    csr = _ensure_fingerprints(ds, spec)

    n_rows = csr.n_rows
    # Duplicates (identical fingerprints, distance 0) are never "diverse": a
    # pick can only be made among DISTINCT fingerprints. Cap n at the number
    # of distinct fingerprints so MaxMin never returns two identical molecules.
    distinct = _distinct_fingerprint_rows(csr)
    if not distinct:  # empty dataset: nothing to pick, nothing to remove
        return ds.filter_with_report(
            [], "diversity_pick", reasons=[], n=0, n_requested=n,
            fingerprint_spec=spec.to_dict(), spec_hash=spec.hash(),
        )
    n_target = min(n, len(distinct))

    if n_target >= n_rows:
        mask = [True] * n_rows
        reasons = [""] * n_rows
        return ds.filter_with_report(
            mask,
            "diversity_pick",
            reasons=reasons,
            n=n_rows,
            n_requested=n,
            fingerprint_spec=spec.to_dict(),
            spec_hash=spec.hash(),
        )

    # MaxMin over the distinct representatives only.
    picked: list[int] = [distinct[0]]
    remaining: list[int] = list(distinct[1:])
    min_dist = np.full(n_rows, np.inf)
    for i in remaining:
        min_dist[i] = _distance(csr, picked[0], i)

    while len(picked) < n_target and remaining:
        best_pos = int(np.argmax([min_dist[i] for i in remaining]))
        pick = remaining.pop(best_pos)
        picked.append(pick)
        for i in remaining:
            d = _distance(csr, pick, i)
            if d < min_dist[i]:
                min_dist[i] = d

    keep_set = set(picked)
    mask = [i in keep_set for i in range(n_rows)]
    reasons = ["" if keep else "removed by diversity selection" for keep in mask]
    return ds.filter_with_report(
        mask,
        "diversity_pick",
        reasons=reasons,
        n=len(picked),
        n_requested=n,
        n_distinct=len(distinct),
        fingerprint_spec=spec.to_dict(),
        spec_hash=spec.hash(),
    )


# ---------------------------------------------------------------------------
# cluster_butina (O(n²) distance matrix, hard-capped)
# ---------------------------------------------------------------------------
def op_cluster_butina(ds: Dataset, params: dict[str, Any]) -> Dataset:
    from rdkit.ML.Cluster import Butina

    from rdkitai.core.config import get_config

    cutoff = params.get("cutoff", 0.3)
    n_rows = len(ds)
    cap = get_config().cluster_max_rows
    if n_rows > cap:
        raise ValueError(
            f"cluster_butina requires an O(n^2) distance matrix; "
            f"{n_rows} rows exceed config.cluster_max_rows={cap}. "
            "Use cluster_leader for large libraries."
        )

    spec = _spec_from_params(params)
    csr = _ensure_fingerprints(ds, spec)

    dists: list[float] = []
    for i in range(n_rows):
        for j in range(i):
            dists.append(_distance(csr, i, j))
    clusters = Butina.ClusterData(dists, n_rows, cutoff, isDistData=True, reordering=False)
    _assign_cluster_column(
        ds, clusters, op="cluster_butina", params=dict(params)
    )
    _record_spec(ds, "cluster_butina", spec, cutoff=cutoff, n_clusters=len(clusters))
    return ds


# ---------------------------------------------------------------------------
# cluster_leader (sphere exclusion, O(n) centres)
# ---------------------------------------------------------------------------
def op_cluster_leader(ds: Dataset, params: dict[str, Any]) -> Dataset:
    cutoff = params.get("cutoff", 0.3)
    spec = _spec_from_params(params)
    csr = _ensure_fingerprints(ds, spec)

    n_rows = csr.n_rows
    centers: list[int] = []
    assignment = [-1] * n_rows
    for i in range(n_rows):
        assigned = False
        for c in centers:
            if _distance(csr, i, c) <= cutoff:
                assignment[i] = assignment[c]
                assigned = True
                break
        if not assigned:
            assignment[i] = len(centers)
            centers.append(i)

    ds.add_column(
        "Cluster",
        assignment,
        record=False,
        derived_op="cluster_leader",
        derived_params=dict(params),
    )
    _record_spec(
        ds, "cluster_leader", spec, cutoff=cutoff, n_clusters=len(centers)
    )
    return ds


def _fp_schema_props() -> dict[str, Any]:
    return {
        "preset": param(
            "string",
            tier="routine",
            default="ECFP4-2048",
            group="Fingerprint",
            help="Named preset (ECFP4-2048, ECFP6-2048, FCFP4-2048, RDKit-2048, MACCS).",
        ),
        "family": param(
            "string",
            tier="advanced",
            default="morgan",
            enum=["morgan", "ecfp", "rdkit", "atompair", "torsion", "maccs"],
            group="Fingerprint",
        ),
        "radius": param(
            "integer", tier="advanced", default=2, minimum=1, maximum=6, group="Fingerprint"
        ),
        "n_bits": param(
            "integer",
            tier="advanced",
            default=2048,
            minimum=64,
            maximum=1_048_576,
            unit="bits",
            group="Fingerprint",
        ),
        "count": param("boolean", tier="advanced", default=False, group="Fingerprint"),
        "sparse": param("boolean", tier="advanced", default=False, group="Fingerprint"),
        "use_chirality": param("boolean", tier="advanced", default=False, group="Fingerprint"),
        "use_features": param("boolean", tier="advanced", default=False, group="Fingerprint"),
    }


def _schema(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return op_schema(props, required)


def register() -> None:
    REGISTRY.register_many(
        [
            Op(
                name="diversity_pick",
                schema=_schema(
                    {
                        "n": param(
                            "integer",
                            tier="routine",
                            default=10,
                            minimum=1,
                            maximum=10_000_000,
                            unit="molecules",
                            group="Selection",
                            help="How many distinct molecules to keep.",
                        ),
                        **_fp_schema_props(),
                    },
                    ["n"],
                ),
                handler=op_diversity_pick,
                docstring="Select n diverse molecules via MaxMin greedy picking.",
                category="search",
                tier="routine",
            ),
            Op(
                name="cluster_butina",
                schema=_schema(
                    {
                        "cutoff": param(
                            "number",
                            tier="routine",
                            default=0.3,
                            minimum=0.0,
                            maximum=1.0,
                            group="Clustering",
                            help="Tanimoto distance cutoff.",
                        ),
                        **_fp_schema_props(),
                    }
                ),
                handler=op_cluster_butina,
                docstring=(
                    "Butina clustering (O(n^2) distance matrix, hard-capped at "
                    "config.cluster_max_rows)."
                ),
                category="search",
                tier="advanced",
            ),
            Op(
                name="cluster_leader",
                schema=_schema(
                    {
                        "cutoff": param(
                            "number",
                            tier="routine",
                            default=0.3,
                            minimum=0.0,
                            maximum=1.0,
                            group="Clustering",
                            help="Sphere-exclusion radius.",
                        ),
                        **_fp_schema_props(),
                    }
                ),
                handler=op_cluster_leader,
                docstring="Sphere-exclusion (leader) clustering for large libraries.",
                category="search",
                tier="advanced",
            ),
        ]
    )
