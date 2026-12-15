"""Standalone emitters for the search, clustering and scaffold operations.

These ops need fingerprints, SMARTS matching or RDKit's clustering code. The
emitted snippets rebuild the same objects from the recorded parameters, so the
script reproduces the engine's rows without importing MolForge.
"""

from __future__ import annotations

from typing import Any

from rdkitai.project.emit_common import ExportError

_ROW_PRINT = '    print("op {name}: {{}} rows".format(len(df)))'


def _finish(name: str) -> str:
    return _ROW_PRINT.format(name=name)


def _require(name: str, params: dict[str, Any], key: str) -> str:
    value = params.get(key)
    if not value:
        raise ExportError(f"{name} needs {key!r} to be exportable")
    return str(value)


def _spec_dict(params: dict[str, Any]) -> dict[str, Any]:
    """Concrete fingerprint spec for *params*, independent of any preset name."""
    from rdkitai.engine.ops_search import _spec_from_params

    return _spec_from_params(params).to_dict()


def _fingerprint_lines(params: dict[str, Any]) -> list[str]:
    """Emit binary bit-sets, matching the engine's on-bits representation."""
    spec = _spec_dict(params)
    return [
        "    from rdkit.Chem import rdFingerprintGenerator as _rdfg",
        "    from rdkit.Chem import MACCSkeys as _MACCSkeys",
        f"    _fp_spec = {spec!r}",
        "    if _fp_spec['family'] == 'maccs':",
        "        _bits = [set(_MACCSkeys.GenMACCSKeys(m).GetOnBits())"
        " if m is not None else set() for m in mols]",
        "    else:",
        "        if _fp_spec['family'] in ('morgan', 'ecfp'):",
        "            _kwargs = {",
        "                'radius': _fp_spec['radius'],",
        "                'fpSize': _fp_spec['n_bits'],",
        "                'includeChirality': _fp_spec['use_chirality'],",
        "            }",
        "            if _fp_spec['count']:",
        "                _kwargs['countSimulation'] = True",
        "            if _fp_spec['use_features']:",
        "                _kwargs['atomInvariantsGenerator'] = (",
        "                    _rdfg.GetMorganFeatureAtomInvGen())",
        "            _fp_gen = _rdfg.GetMorganGenerator(**_kwargs)",
        "        elif _fp_spec['family'] == 'rdkit':",
        "            _fp_gen = _rdfg.GetRDKitFPGenerator(fpSize=_fp_spec['n_bits'])",
        "        elif _fp_spec['family'] == 'atompair':",
        "            _fp_gen = _rdfg.GetAtomPairGenerator(fpSize=_fp_spec['n_bits'])",
        "        elif _fp_spec['family'] == 'torsion':",
        "            _fp_gen = _rdfg.GetTopologicalTorsionGenerator(",
        "                fpSize=_fp_spec['n_bits'])",
        "        else:",
        "            raise SystemExit(",
        "                'unsupported fingerprint family: ' + _fp_spec['family'])",
        "        _bits = [set(_fp_gen.GetFingerprint(m).GetOnBits())"
        " if m is not None else set() for m in mols]",
        "    def _dist(a, b):",
        "        union = len(a | b)",
        "        return 1.0 - (len(a & b) / union if union else 0.0)",
    ]


# ---------------------------------------------------------------------------
# substructure
# ---------------------------------------------------------------------------
def emit_substructure_match(name: str, params: dict[str, Any]) -> str:
    smarts = _require(name, params, "smarts")
    column = params.get("column", "Match")
    return "\n".join(
        [
            f"    _match_pattern = Chem.MolFromSmarts({smarts!r})",
            "    if _match_pattern is None:",
            f"        raise SystemExit('invalid SMARTS: {smarts}')",
            f"    df[{column!r}] = [",
            "        None if m is None else bool(m.HasSubstructMatch(_match_pattern))",
            "        for m in mols",
            "    ]",
            _finish(name),
        ]
    )


def emit_filter_substructure(name: str, params: dict[str, Any]) -> str:
    smarts = _require(name, params, "smarts")
    return "\n".join(
        [
            f"    _match_pattern = Chem.MolFromSmarts({smarts!r})",
            "    if _match_pattern is None:",
            f"        raise SystemExit('invalid SMARTS: {smarts}')",
            "    keep = [m is not None and m.HasSubstructMatch(_match_pattern)"
            " for m in mols]",
            "    df = df[keep].reset_index(drop=True)",
            "    mols = [m for m, k in zip(mols, keep) if k]",
            _finish(name),
        ]
    )


def emit_mcs(name: str, params: dict[str, Any]) -> str:
    query = _require(name, params, "query")
    column = params.get("column", "MCS")
    return "\n".join(
        [
            "    from rdkit.Chem import rdFMCS as _rdFMCS",
            f"    _mcs_query = Chem.MolFromSmiles({query!r})",
            "    if _mcs_query is None:",
            f"        raise SystemExit('invalid query SMILES: {query}')",
            "    def _mcs_value(m):",
            "        if m is None:",
            "            return None",
            "        try:",
            "            result = _rdFMCS.FindMCS([m, _mcs_query], timeout=5)",
            "        except Exception:",
            "            return None",
            "        return result.smartsString or None",
            f"    df[{column!r}] = [_mcs_value(m) for m in mols]",
            _finish(name),
        ]
    )


# ---------------------------------------------------------------------------
# sidecar-only steps
# ---------------------------------------------------------------------------
def emit_similarity_matrix(name: str, params: dict[str, Any]) -> str:
    spec = _spec_dict(params)
    return "\n".join(
        [
            "    # similarity_matrix writes a sidecar matrix, never a CSV column:",
            f"    # fingerprint_spec {spec!r}",
            _finish(name),
        ]
    )


def emit_scaffold_series(name: str, params: dict[str, Any]) -> str:
    min_size = int(params.get("min_series_size", 2))
    return "\n".join(
        [
            "    # summarize_scaffold_series records a summary in the session history",
            "    # and writes no column; recomputed here so the count still prints.",
            "    from collections import Counter as _Counter",
            "    _series_scaffolds = [",
            "        Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))",
            "        if m is not None else ''",
            "        for m in mols",
            "    ]",
            "    _series_counts = _Counter(s for s in _series_scaffolds if s)",
            f"    _n_series = sum(1 for _s, _c in _series_counts.items()"
            f" if _c >= {min_size})",
            "    print('  scaffold series: %d' % _n_series)",
            _finish(name),
        ]
    )


# ---------------------------------------------------------------------------
# clustering / diversity
# ---------------------------------------------------------------------------
def emit_diversity_pick(name: str, params: dict[str, Any]) -> str:
    n = params.get("n")
    if not n:
        raise ExportError("diversity_pick needs 'n' to be exportable")
    lines = _fingerprint_lines(params)
    lines += [
        "    _distinct = []",
        "    _seen_keys = set()",
        "    for _i in range(len(mols)):",
        "        _key = tuple(sorted(_bits[_i]))",
        "        if _key not in _seen_keys:",
        "            _seen_keys.add(_key)",
        "            _distinct.append(_i)",
        f"    _n_target = min({int(n)}, len(_distinct))",
        "    if not _distinct:",
        "        keep = [False] * len(mols)",
        "    elif _n_target >= len(mols):",
        "        keep = [True] * len(mols)",
        "    else:",
        "        _picked = [_distinct[0]]",
        "        _remaining = list(_distinct[1:])",
        "        _min_dist = {i: float('inf') for i in range(len(mols))}",
        "        for _i in _remaining:",
        "            _min_dist[_i] = _dist(_bits[_picked[0]], _bits[_i])",
        "        while len(_picked) < _n_target and _remaining:",
        "            _best_pos = 0",
        "            _best_val = None",
        "            for _pos, _i in enumerate(_remaining):",
        "                if _best_val is None or _min_dist[_i] > _best_val:",
        "                    _best_val = _min_dist[_i]",
        "                    _best_pos = _pos",
        "            _pick = _remaining.pop(_best_pos)",
        "            _picked.append(_pick)",
        "            for _i in _remaining:",
        "                _d = _dist(_bits[_pick], _bits[_i])",
        "                if _d < _min_dist[_i]:",
        "                    _min_dist[_i] = _d",
        "        _kept = set(_picked)",
        "        keep = [_i in _kept for _i in range(len(mols))]",
        "    df = df[keep].reset_index(drop=True)",
        "    mols = [m for m, k in zip(mols, keep) if k]",
        _finish(name),
    ]
    return "\n".join(lines)


def emit_cluster_butina(name: str, params: dict[str, Any]) -> str:
    cutoff = float(params.get("cutoff", 0.3))
    lines = _fingerprint_lines(params)
    lines += [
        "    from rdkit.ML.Cluster import Butina as _Butina",
        "    _dists = []",
        "    for _i in range(len(mols)):",
        "        for _j in range(_i):",
        "            _dists.append(_dist(_bits[_i], _bits[_j]))",
        f"    _clusters = _Butina.ClusterData(_dists, len(mols), {cutoff!r},",
        "                                isDistData=True, reordering=False)",
        "    _cluster_ids = [-1] * len(mols)",
        "    for _cid, _members in enumerate(_clusters):",
        "        for _member in _members:",
        "            _cluster_ids[int(_member)] = _cid",
        "    df['Cluster'] = _cluster_ids",
        _finish(name),
    ]
    return "\n".join(lines)


def emit_cluster_leader(name: str, params: dict[str, Any]) -> str:
    cutoff = float(params.get("cutoff", 0.3))
    lines = _fingerprint_lines(params)
    lines += [
        "    _centers = []",
        "    _assignment = [-1] * len(mols)",
        "    for _i in range(len(mols)):",
        "        _assigned = False",
        "        for _c in _centers:",
        f"            if _dist(_bits[_i], _bits[_c]) <= {cutoff!r}:",
        "                _assignment[_i] = _assignment[_c]",
        "                _assigned = True",
        "                break",
        "        if not _assigned:",
        "            _assignment[_i] = len(_centers)",
        "            _centers.append(_i)",
        "    df['Cluster'] = _assignment",
        _finish(name),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# scaffolds
# ---------------------------------------------------------------------------
def emit_scaffold_variant(name: str, params: dict[str, Any]) -> str:
    scaffold_type = params.get("scaffold_type", "murcko")
    column = params.get("column") or f"Scaffold_{scaffold_type}"
    if scaffold_type == "murcko":
        expr = "Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))"
        lines = [
            "    def _scaffold_value(m):",
            "        if m is None:",
            "            return ''",
            "        try:",
            f"            return {expr}",
            "        except Exception:",
            "            return ''",
        ]
    elif scaffold_type == "generic_framework":
        lines = [
            "    def _scaffold_value(m):",
            "        if m is None:",
            "            return ''",
            "        try:",
            "            _scaf = MurckoScaffold.GetScaffoldForMol(m)",
            "            return Chem.MolToSmiles(",
            "                MurckoScaffold.MakeScaffoldGeneric(_scaf))",
            "        except Exception:",
            "            return ''",
        ]
    elif scaffold_type == "ring_only":
        lines = [
            "    def _scaffold_value(m):",
            "        if m is None:",
            "            return ''",
            "        try:",
            "            _ring_atoms = set()",
            "            for _ring in m.GetRingInfo().AtomRings():",
            "                _ring_atoms.update(_ring)",
            "            if not _ring_atoms:",
            "                return ''",
            "            _rw = Chem.RWMol()",
            "            _idx_map = {}",
            "            for _atom in m.GetAtoms():",
            "                if _atom.GetIdx() in _ring_atoms:",
            "                    _idx_map[_atom.GetIdx()] = _rw.AddAtom(",
            "                        Chem.Atom(_atom.GetAtomicNum()))",
            "            for _bond in m.GetBonds():",
            "                _i = _bond.GetBeginAtomIdx()",
            "                _j = _bond.GetEndAtomIdx()",
            "                if _i in _ring_atoms and _j in _ring_atoms:",
            "                    _rw.AddBond(_idx_map[_i], _idx_map[_j],",
            "                                _bond.GetBondType())",
            "            _out = _rw.GetMol()",
            "            Chem.SanitizeMol(_out)",
            "            return Chem.MolToSmiles(_out, canonical=True)",
            "        except Exception:",
            "            return ''",
        ]
    else:
        raise ExportError(f"unknown scaffold_type {scaffold_type!r}")
    lines += [
        f"    df[{column!r}] = [_scaffold_value(m) for m in mols]",
        _finish(name),
    ]
    return "\n".join(lines)


def emit_rgroup_decompose(name: str, params: dict[str, Any]) -> str:
    core = _require(name, params, "core_smarts")
    return "\n".join(
        [
            "    from rdkit.Chem import rdRGroupDecomposition as _rdRGD",
            f"    _rgd_core = Chem.MolFromSmarts({core!r})",
            "    if _rgd_core is None:",
            f"        raise SystemExit('invalid core SMARTS: {core}')",
            "    _rgd = _rdRGD.RGroupDecomposition([_rgd_core])",
            "    for _m in mols:",
            "        if _m is None:",
            "            continue",
            "        try:",
            "            _rgd.Add(_m)",
            "        except Exception:",
            "            pass",
            "    _rgd.Process()",
            "    _rgd_columns = _rgd.GetRGroupsAsColumns()",
            "    df = pd.DataFrame({",
            "        key: [Chem.MolToSmiles(x) if x is not None else None",
            "              for x in values]",
            "        for key, values in _rgd_columns.items()",
            "    })",
            "    # The engine's decomposed dataset has no SMILES column, so later",
            "    # structure steps see missing molecules — mirrored here.",
            "    mols = [None] * len(df)",
            _finish(name),
        ]
    )


def emit_merge_datasets(name: str, params: dict[str, Any]) -> str:
    """A merged library needs the second input, which the script never has."""
    raise ExportError(
        "merge_datasets cannot be exported: the merged library is a second input "
        "file, not something pipeline.py can recompute from one SMILES list."
    )


EMITTERS = {
    "substructure_match": emit_substructure_match,
    "filter_substructure": emit_filter_substructure,
    "mcs": emit_mcs,
    "similarity_matrix": emit_similarity_matrix,
    "summarize_scaffold_series": emit_scaffold_series,
    "diversity_pick": emit_diversity_pick,
    "cluster_butina": emit_cluster_butina,
    "cluster_leader": emit_cluster_leader,
    "compute_scaffold_variant": emit_scaffold_variant,
    "rgroup_decompose": emit_rgroup_decompose,
    "merge_datasets": emit_merge_datasets,
}


def emit_search_step(name: str, params: dict[str, Any]) -> str | None:
    """Return the standalone snippet for *name*, or ``None`` if it is not ours."""
    emitter = EMITTERS.get(name)
    if emitter is None:
        return None
    return emitter(name, params)
