"""Search operations: substructure, similarity, and MCS."""

from __future__ import annotations

from typing import Any

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.fp.backends import rdkit_cpu
from rdkitai.engine.fp.spec import FingerprintSpec
from rdkitai.engine.fp.store import fp_store, tanimoto_similarities
from rdkitai.engine.registry import REGISTRY, Op, op_schema, param

#: Sidecar for similarity matrices (artifact, never in the DataFrame).
_MATRICES: dict[str, Any] = {}


def _spec_from_params(params: dict[str, Any]) -> FingerprintSpec:
    preset = params.get("preset")
    if preset:
        return FingerprintSpec.from_preset(preset)
    return FingerprintSpec(
        family=params.get("family", "morgan"),
        radius=params.get("radius", 2),
        n_bits=params.get("n_bits", 2048),
        count=params.get("count", False),
        sparse=params.get("sparse", False),
        use_chirality=params.get("use_chirality", False),
        use_features=params.get("use_features", False),
    )


def _ensure_fingerprints(ds: Dataset, spec: FingerprintSpec):
    """Return the cached CSR for *spec*, computing it on first use (P2.3)."""
    csr = fp_store.get(ds.uid, spec.hash())
    if csr is None:
        rows = rdkit_cpu.compute_smiles(ds.smiles_list(), spec)
        csr = fp_store.put(ds.uid, spec.hash(), rows)
    return csr


def _query_indices(query_mol, spec: FingerprintSpec) -> list[int]:
    return rdkit_cpu.fingerprint(query_mol, spec)[0]


def _parsed_flags(smiles: list) -> list[bool]:
    """Parseability per row, without retaining a list of Mols (P6.1)."""
    from rdkitai.engine.molecules import mol_from_smiles

    return [mol_from_smiles(smile) is not None for smile in smiles]


def _similarities(
    ds: Dataset,
    spec: FingerprintSpec,
    query_smiles: str,
    query_bits: list[int],
    smiles: list,
):
    """Compute the similarity vector through the routed backend (P7.1)."""
    from rdkitai.engine.fp.routing import similarity_vector

    return similarity_vector(
        smiles,
        spec,
        query_smiles,
        query_bits,
        dataset_uid=ds.uid,
        smiles_digest=ds.smiles_digest(),
        brute_force=lambda: tanimoto_similarities(ds.uid, spec.hash(), query_bits),
    )


def op_substructure(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Tag rows matching a SMARTS pattern in a boolean column."""
    from rdkit import Chem

    from rdkitai.engine.dataset import Operation
    from rdkitai.engine.transaction import FailureCollector

    pattern = Chem.MolFromSmarts(params["smarts"])
    if pattern is None:
        raise ValueError(f"Invalid SMARTS pattern: {params['smarts']!r}")
    column = params.get("column", "Match")
    values: list[bool | None] = []
    failures = FailureCollector("substructure_match")
    smiles = ds.smiles_list()
    for i, mol in enumerate(ds.mols):
        if mol is None:
            values.append(None)
            failures.add(
                ds.row_ids[i],
                smiles[i] if i < len(smiles) else "",
                "parse",
                "unparseable SMILES",
            )
        else:
            values.append(mol.HasSubstructMatch(pattern))
    n_before = len(ds)
    op_params = {"smarts": params["smarts"], "column": column}
    ds.add_column(
        column,
        values,
        record=False,
        derived_op="substructure_match",
        derived_params=op_params,
    )
    detail: dict[str, Any] = dict(op_params)
    if failures.n_total:
        detail.update(failures.summary())
    ds._history.append(Operation("substructure_match", detail, n_before, len(ds)))
    return ds


def op_filter_substructure(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Keep only rows matching a SMARTS pattern."""
    from rdkitai.engine.view_filters import substructure_mask

    smiles = ds.smiles_list()
    mask = substructure_mask(smiles, params["smarts"], invert=False)
    reasons = [
        "" if keep else f"no substructure match for {params['smarts']}" for keep in mask
    ]
    return ds.filter_with_report(
        mask.tolist(), "filter_substructure", reasons=reasons, smarts=params["smarts"]
    )


def op_similarity(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Add a Tanimoto similarity column vs a query SMILES."""
    from rdkit import Chem

    from rdkitai.engine.dataset import Operation

    query = Chem.MolFromSmiles(params["query"])
    if query is None:
        raise ValueError(f"Invalid query SMILES: {params['query']!r}")
    from rdkitai.engine.transaction import FailureCollector

    spec = _spec_from_params(params)
    _ensure_fingerprints(ds, spec)
    query_bits = _query_indices(query, spec)
    smiles = ds.smiles_list()
    sims, choice = _similarities(ds, spec, params["query"], query_bits, smiles)
    column = params.get("column", "Similarity")
    values = [
        score if parsed else None
        for parsed, score in zip(_parsed_flags(smiles), sims, strict=False)
    ]
    failures = FailureCollector("similarity_search")
    smiles = ds.smiles_list()
    for i, value in enumerate(values):
        if value is None:
            failures.add(
                ds.row_ids[i],
                smiles[i] if i < len(smiles) else "",
                "parse",
                "unparseable SMILES",
            )
    n_before = len(ds)
    op_params = {
        "query": params["query"],
        "column": column,
        "fingerprint_spec": spec.to_dict(),
        "spec_hash": spec.hash(),
        **choice.provenance(),
    }
    ds.add_column(
        column,
        values,
        record=False,
        derived_op="similarity_search",
        derived_params=op_params,
    )
    detail: dict[str, Any] = dict(op_params)
    if failures.n_total:
        detail.update(failures.summary())
    ds._history.append(Operation("similarity_search", detail, n_before, len(ds)))
    return ds


def op_filter_similarity(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Keep only rows with similarity >= threshold vs a query SMILES."""
    from rdkitai.engine.view_filters import similarity_scores, similarity_threshold

    query = params["query"]
    spec = _spec_from_params(params)
    threshold = params.get("threshold", 0.7)
    smiles = ds.smiles_list()
    scores, choice = similarity_scores(
        smiles,
        query,
        spec,
        dataset_uid=ds.uid,
        smiles_digest=ds.smiles_digest(),
    )
    mask = similarity_threshold(scores, threshold)
    reasons = [
        "" if keep else f"similarity {scores[i]:.3f} < {threshold}"
        for i, keep in enumerate(mask)
    ]
    return ds.filter_with_report(
        mask.tolist(),
        "filter_similarity",
        reasons=reasons,
        query=query,
        threshold=threshold,
        fingerprint_spec=spec.to_dict(),
        spec_hash=spec.hash(),
        **choice.provenance(),
    )


def op_compute_fingerprint(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Compute fingerprints into the sidecar (never the DataFrame)."""
    from rdkitai.engine.dataset import Operation

    spec = _spec_from_params(params)
    _ensure_fingerprints(ds, spec)
    ds._history.append(
        Operation(
            "compute_fingerprint",
            {"fingerprint_spec": spec.to_dict(), "spec_hash": spec.hash()},
            len(ds),
            len(ds),
        )
    )
    return ds


def op_similarity_matrix(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Compute a pairwise Tanimoto matrix into the sidecar."""
    import numpy as np

    from rdkitai.engine.dataset import Operation

    spec = _spec_from_params(params)
    csr = _ensure_fingerprints(ds, spec)
    n = csr.n_rows
    rows = [set(csr.indices[csr.indptr[i] : csr.indptr[i + 1]].tolist()) for i in range(n)]
    matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i, n):
            inter = len(rows[i] & rows[j])
            union = len(rows[i]) + len(rows[j]) - inter
            value = inter / union if union else 0.0
            matrix[i, j] = value
            matrix[j, i] = value
    _MATRICES[ds.uid] = matrix
    ds._history.append(
        Operation(
            "similarity_matrix",
            {"fingerprint_spec": spec.to_dict(), "spec_hash": spec.hash(), "n_rows": n},
            len(ds),
            len(ds),
        )
    )
    return ds


def get_similarity_matrix(ds: Dataset):
    """Return the cached similarity matrix for *ds*, or None."""
    return _MATRICES.get(ds.uid)


def op_mcs(ds: Dataset, params: dict[str, Any]) -> Dataset:
    """Add an MCS SMILES column comparing each molecule to a query."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS

    query = Chem.MolFromSmiles(params["query"])
    if query is None:
        raise ValueError(f"Invalid query SMILES: {params['query']!r}")
    from rdkitai.engine.transaction import FailureCollector

    column = params.get("column", "MCS")
    values: list[str | None] = []
    failures = FailureCollector("mcs")
    smiles = ds.smiles_list()
    for i, mol in enumerate(ds.mols):
        if mol is None:
            values.append(None)
            failures.add(
                ds.row_ids[i],
                smiles[i] if i < len(smiles) else "",
                "parse",
                "unparseable SMILES",
            )
            continue
        try:
            res = rdFMCS.FindMCS([mol, query], timeout=5)
            values.append(res.smartsString or None)
        except Exception:
            values.append(None)
            failures.add(
                ds.row_ids[i],
                smiles[i] if i < len(smiles) else "",
                "mcs",
                "MCS search failed",
            )
    n_before = len(ds)
    op_params = {"query": params["query"], "column": column}
    ds.add_column(
        column,
        values,
        record=False,
        derived_op="mcs",
        derived_params=op_params,
    )
    from rdkitai.engine.dataset import Operation

    detail: dict[str, Any] = dict(op_params)
    if failures.n_total:
        detail.update(failures.summary())
    ds._history.append(Operation("mcs", detail, n_before, len(ds)))
    return ds


def _op_schema(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return op_schema(props, required)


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
            help="Ignored when preset is set (and not overridden).",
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


def register() -> None:
    REGISTRY.register_many(
        [
            Op(
                name="substructure_match",
                schema=_op_schema(
                    {
                        "smarts": param(
                            "string",
                            tier="routine",
                            group="Pattern",
                            help="SMARTS pattern to match.",
                        ),
                        "column": param(
                            "string",
                            tier="advanced",
                            default="Match",
                            group="Column",
                            help="Boolean column to write.",
                        ),
                    },
                    ["smarts"],
                ),
                handler=op_substructure,
                docstring="Tag rows whose molecule matches a SMARTS pattern.",
                category="search",
                tier="advanced",
            ),
            Op(
                name="filter_substructure",
                schema=_op_schema(
                    {
                        "smarts": param(
                            "string",
                            tier="routine",
                            group="Pattern",
                            help="SMARTS pattern to keep.",
                        )
                    },
                    ["smarts"],
                ),
                handler=op_filter_substructure,
                docstring="Keep only rows whose molecule matches a SMARTS pattern.",
                category="search",
                tier="advanced",
            ),
            Op(
                name="compute_fingerprint",
                schema=_op_schema(_fp_schema_props()),
                handler=op_compute_fingerprint,
                docstring="Compute fingerprints into the sidecar store (never the DataFrame).",
                category="search",
                tier="routine",
                output="sidecar",
            ),
            Op(
                name="similarity_search",
                schema=_op_schema(
                    {
                        "query": param(
                            "string",
                            tier="routine",
                            group="Query",
                            help="Query SMILES (never sent to a provider).",
                        ),
                        "column": param(
                            "string",
                            tier="advanced",
                            default="Similarity",
                            group="Column",
                            help="Similarity column to write.",
                        ),
                        **_fp_schema_props(),
                    },
                    ["query"],
                ),
                handler=op_similarity,
                docstring="Compute Tanimoto similarity to a query SMILES (fingerprints cached).",
                category="search",
                tier="advanced",
            ),
            Op(
                name="filter_similarity",
                schema=_op_schema(
                    {
                        "query": param(
                            "string",
                            tier="routine",
                            group="Query",
                            help="Query SMILES (never sent to a provider).",
                        ),
                        "threshold": param(
                            "number",
                            tier="routine",
                            default=0.7,
                            minimum=0.0,
                            maximum=1.0,
                            group="Query",
                            help="Keep rows at or above this Tanimoto similarity.",
                        ),
                        **_fp_schema_props(),
                    },
                    ["query"],
                ),
                handler=op_filter_similarity,
                docstring="Keep rows with Tanimoto similarity >= threshold to a query SMILES.",
                category="search",
                tier="advanced",
            ),
            Op(
                name="similarity_matrix",
                schema=_op_schema(_fp_schema_props()),
                handler=op_similarity_matrix,
                docstring="Compute a pairwise Tanimoto similarity matrix into the sidecar.",
                category="search",
                tier="advanced",
                output="sidecar",
            ),
            Op(
                name="mcs",
                schema=_op_schema(
                    {
                        "query": param(
                            "string",
                            tier="routine",
                            group="Query",
                            help="Query SMILES (never sent to a provider).",
                        ),
                        "column": param(
                            "string",
                            tier="advanced",
                            default="MCS",
                            group="Column",
                            help="Column for the MCS SMARTS.",
                        ),
                    },
                    ["query"],
                ),
                handler=op_mcs,
                docstring="Compute the maximum common substructure with a query SMILES.",
                category="search",
                tier="advanced",
            ),
        ]
    )
