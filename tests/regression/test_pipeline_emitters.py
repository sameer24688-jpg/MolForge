"""P8.4 - the exported pipeline reproduces preset runs standalone.

The emitted script must run with nothing but RDKit + pandas and reproduce the
engine's columns for the full ``triage-v1``, ``analog-v1`` and ``screen-v1``
chains, including ``compute_logd``, the scorecard and the cluster/search steps.

The only columns the script does not reproduce are the engine-side audit
columns ``_rdkitai_salt_flag`` and ``_rdkitai_removed_fragments``: they record
*how* a structure was standardized, not chemistry that was computed, and
``docs``-level parity for those lives in the session bundle (``results.csv``),
not in the standalone script.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY, presets
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.filters import SMARTS_RULE_SETS
from rdkitai.engine.io_molecular import read_smiles
from rdkitai.engine.io_tabular import write_csv
from rdkitai.project.script_export import export_pipeline

_SMILES = [
    "CCO",
    "CC(=O)O",
    "c1ccncc1",
    "CCN",
    "c1ccccc1O",
    "[Na+].[O-]c1ccccc1",
    "c1ccc2[nH]ccc2c1",
    "CC(=O)Nc1ccccc1",
    "CCCCCCCC",
    "OC(=O)c1ccccc1O",
    "C[N+](C)(C)C",
    "not_a_smiles",
]

_AUDIT_COLUMNS = {"_rdkitai_salt_flag", "_rdkitai_removed_fragments"}


def _run_export(
    tmp_path: Path, prepare, smiles: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = tmp_path / "input.smi"
    source.write_text("\n".join(smiles or _SMILES) + "\n", encoding="utf-8")
    ds = read_smiles(source).dataset
    prepare(ds)
    engine_csv = tmp_path / "engine.csv"
    write_csv(ds, engine_csv)
    script = export_pipeline(ds, tmp_path / "script.csv", input_path=source)
    _run_script(script, source, tmp_path / "script.csv")
    engine = pd.read_csv(engine_csv, keep_default_na=False).astype(str)
    script_df = pd.read_csv(tmp_path / "script.csv", keep_default_na=False).astype(str)
    return engine, script_df


def _run_script(script: Path, source: Path, output: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(script), str(source), str(output)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _comparable(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [column for column in frame.columns if column not in _AUDIT_COLUMNS]
    return frame[keep]


def _assert_frames_equal(engine: pd.DataFrame, script_df: pd.DataFrame) -> None:
    """Every non-audit column must match row for row, in the same order."""
    engine = _comparable(engine)
    assert list(engine.columns) == list(script_df.columns)
    assert len(engine) == len(script_df)
    for column in engine.columns:
        assert engine[column].tolist() == script_df[column].tolist(), column


@pytest.mark.parametrize(
    "preset,params",
    [
        ("triage-v1", {}),
        ("analog-v1", {"query": "CCO"}),
        ("screen-v1", {}),
    ],
)
def test_preset_export_matches_engine(tmp_path: Path, preset: str, params: dict):
    def prepare(ds):
        presets.run_preset(ds, preset, **params)

    engine, script_df = _run_export(tmp_path, prepare)
    _assert_frames_equal(engine, script_df)
    # The audit columns stay documented as engine-only rather than silently wrong.
    assert set(pd.read_csv(tmp_path / "engine.csv").columns) >= _AUDIT_COLUMNS


def test_logd_emitter_reproduces_flags_and_columns(tmp_path: Path):
    def prepare(ds):
        REGISTRY.execute("sanitize", ds, {})
        REGISTRY.execute("compute_logd", ds, {"pH": [7.4, 5.0], "pka_source": "rules"})

    engine, script_df = _run_export(tmp_path, prepare)
    for column in ("LogD_pH7.4", "LogD_pH5", "_rdkitai_flag", "_rdkitai_pka_source"):
        assert column in script_df.columns
        assert engine[column].tolist() == script_df[column].tolist(), column
    flags = engine["_rdkitai_flag"].tolist()
    assert "permanent_charge" in flags
    assert "mixture" in flags


def test_logd_emitter_honours_the_pka_column(tmp_path: Path):
    """Column-derived pKa cannot be replayed, so export fails closed."""
    from rdkitai.project.script_export import ExportError

    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"]}), smiles_col="SMILES")
    REGISTRY.execute("sanitize", ds, {})
    ds.add_column("pKa", [4.76], record=False)
    REGISTRY.execute(
        "compute_logd", ds, {"pH": [7.4], "pka_source": "column", "pka_column": "pKa"}
    )
    with pytest.raises(ExportError, match="pka_source='column'"):
        export_pipeline(ds, tmp_path / "out.csv", input_path=tmp_path / "in.smi")


def test_scaffold_emitter_matches_the_engine(tmp_path: Path):
    def prepare(ds):
        REGISTRY.execute("sanitize", ds, {})
        REGISTRY.execute("compute_murckoscaffold", ds, {})

    engine, script_df = _run_export(tmp_path, prepare)
    assert engine["MurckoScaffold"].tolist() == script_df["MurckoScaffold"].tolist()


# ---------------------------------------------------------------------------
# Emitter coverage — the whole registry, not just the presets
# ---------------------------------------------------------------------------
#: Ops that genuinely cannot be replayed from one SMILES list, with the reason
#: the emitter gives. Every other registered op must emit.
_UNEXPORTABLE = {
    "merge_datasets": "second input file",
    "import_docking_scores": "docking scores come from a file",
    "compute_composite_score": "comes from a docking file",
}


def _params_for(op) -> dict:
    """A schema-valid sample of an op's parameters, for the coverage probe."""
    params: dict = {}
    for name, prop in op.schema.get("properties", {}).items():
        meta = prop.get("x-rdkitai", {})
        if "default" in meta and meta["default"] is not None:
            params[name] = meta["default"]
    for name in op.schema.get("required", []) or []:
        if name in params:
            continue
        params[name] = {
            "smarts": "c1ccccc1",
            "core_smarts": "c1ccccc1",
            "query": "CCO",
        }.get(name, 1)
    return params


def test_every_registered_op_has_an_emitter_or_a_documented_reason():
    """Coverage cannot rot again: a new op without an emitter fails here."""
    from rdkitai.project.script_export import ExportError, emit_step

    unexportable: dict[str, str] = {}
    for name in REGISTRY.names():
        params = _params_for(REGISTRY.get(name))
        try:
            emit_step(name, params)
        except ExportError as exc:
            unexportable[name] = str(exc)
    # filter_numeric_range is conditional: it needs min or max, which the probe
    # does not supply. Everything else must emit.
    unexportable.pop("filter_numeric_range", None)
    assert set(unexportable) == set(_UNEXPORTABLE), sorted(unexportable)
    for name, reason in _UNEXPORTABLE.items():
        assert reason in unexportable[name], name


def test_a_numeric_range_filter_without_bounds_cannot_be_exported():
    from rdkitai.project.script_export import ExportError, emit_step

    with pytest.raises(ExportError, match="requires min or max"):
        emit_step("filter_numeric_range", {"column": "MW"})


# ---------------------------------------------------------------------------
# G4.2 — shared-mask filter ops
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"invert": True},
        {"keep_missing": True},
        {"invert": True, "keep_missing": True},
    ],
)
def test_filter_numeric_range_emitter_matches_the_engine(tmp_path: Path, extra: dict):
    def prepare(ds):
        REGISTRY.execute("compute_mw", ds, {})
        REGISTRY.execute(
            "filter_numeric_range", ds, {"column": "MW", "min": 30, "max": 120, **extra}
        )

    engine, script_df = _run_export(tmp_path, prepare)
    _assert_frames_equal(engine, script_df)


@pytest.mark.parametrize(
    "op,params",
    [
        ("filter_category", {"column": "SMILES", "values": ["CCO", "CCN", "c1ccncc1"]}),
        ("filter_category", {"column": "SMILES", "values": ["CCO"], "invert": True}),
        ("filter_text", {"column": "SMILES", "pattern": "c1", "mode": "contains"}),
        ("filter_text", {"column": "SMILES", "pattern": "^CCO$", "mode": "regex", "case": True}),
        ("filter_keys", {"column": "SMILES", "values": ["CCO", "c1ccccc1O"]}),
    ],
)
def test_category_text_keys_emitters_match_the_engine(tmp_path: Path, op: str, params: dict):
    def prepare(ds):
        REGISTRY.execute(op, ds, params)

    engine, script_df = _run_export(tmp_path, prepare)
    _assert_frames_equal(engine, script_df)


# ---------------------------------------------------------------------------
# Rule-set filters
# ---------------------------------------------------------------------------
_RULE_SMILES = [
    "CCO",
    "c1ccncc1",
    "c1ccccc1O",
    "CCCCCCCC",
    "OC(=O)c1ccccc1O",
    "O=C1C=CC(=O)C=C1",
    "CN(C)C(=N)NC(=N)N",
    "CS(=O)(=O)NC(=O)Nc1ccccc1",
    "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCC",
]


@pytest.mark.parametrize(
    "rule_set",
    [
        *sorted(SMARTS_RULE_SETS),
        "rule_of_three",
        "rule_of_four",
        "rule_of_xu",
    ],
)
def test_rule_set_filter_emitters_keep_the_same_rows(tmp_path: Path, rule_set: str):
    def prepare(ds):
        REGISTRY.execute(f"filter_{rule_set}", ds, {})

    engine, script_df = _run_export(tmp_path, prepare, smiles=_RULE_SMILES)
    assert engine["SMILES"].tolist() == script_df["SMILES"].tolist(), rule_set


# ---------------------------------------------------------------------------
# Search, clustering and scaffolds
# ---------------------------------------------------------------------------
_SEARCH_STEPS = [
    ("compute_scaffold_variant", {"scaffold_type": "murcko"}),
    ("compute_scaffold_variant", {"scaffold_type": "generic_framework"}),
    ("compute_scaffold_variant", {"scaffold_type": "ring_only"}),
    ("substructure_match", {"smarts": "c1ccccc1"}),
    ("mcs", {"query": "c1ccccc1O"}),
    ("similarity_search", {"query": "CCO"}),
    ("diversity_pick", {"n": 5}),
    ("cluster_butina", {"cutoff": 0.4}),
    ("cluster_leader", {"cutoff": 0.4}),
    ("summarize_scaffold_series", {"min_series_size": 2}),
]


def test_search_and_cluster_emitters_match_the_engine(tmp_path: Path):
    def prepare(ds):
        for name, params in _SEARCH_STEPS:
            REGISTRY.execute(name, ds, params)

    engine, script_df = _run_export(tmp_path, prepare)
    _assert_frames_equal(engine, script_df)


def test_rgroup_decomposition_emitter_matches_the_engine(tmp_path: Path):
    source = tmp_path / "input.smi"
    source.write_text(
        "c1ccc(cc1)CC(=O)O\nc1ccc(cc1)CCC(=O)O\nc1ccc(cc1)CN\nCCCC\n",
        encoding="utf-8",
    )
    ds = read_smiles(source).dataset
    decomposed = REGISTRY.execute("rgroup_decompose", ds, {"core_smarts": "c1ccccc1"})
    engine_csv = tmp_path / "engine.csv"
    write_csv(decomposed, engine_csv)
    script = export_pipeline(decomposed, tmp_path / "script.csv", input_path=source)
    _run_script(script, source, tmp_path / "script.csv")
    _assert_frames_equal(
        pd.read_csv(engine_csv, keep_default_na=False).astype(str),
        pd.read_csv(tmp_path / "script.csv", keep_default_na=False).astype(str),
    )


# ---------------------------------------------------------------------------
# Docking emitters
# ---------------------------------------------------------------------------
def test_docking_readiness_emitter_matches_the_engine(tmp_path: Path):
    def prepare(ds):
        REGISTRY.execute("assess_docking_readiness", ds, {})

    engine, script_df = _run_export(tmp_path, prepare)
    _assert_frames_equal(engine, script_df)


def test_docking_import_refuses_to_export(tmp_path: Path):
    """Scores from an external file cannot be rebuilt from the SMILES list."""
    from rdkitai.project.script_export import ExportError

    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"], "Name": ["a"]}), smiles_col="SMILES")
    scores = tmp_path / "scores.csv"
    scores.write_text("Name,Score\na,-1.0\n", encoding="utf-8")
    REGISTRY.execute("import_docking_scores", ds, {"path": str(scores)})
    with pytest.raises(ExportError, match="cannot be exported"):
        export_pipeline(ds, tmp_path / "out.csv", input_path=tmp_path / "in.smi")


def test_composite_score_refuses_to_export(tmp_path: Path):
    """The composite ranks on an imported column, so a replay cannot rebuild it."""
    from rdkitai.project.script_export import ExportError

    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"], "Name": ["a"]}), smiles_col="SMILES")
    scores = tmp_path / "scores.csv"
    scores.write_text("Name,Score\na,-1.0\n", encoding="utf-8")
    REGISTRY.execute("import_docking_scores", ds, {"path": str(scores)})
    ds.add_column("QED", [0.5], record=False)
    REGISTRY.execute("compute_composite_score", ds, {})
    with pytest.raises(ExportError, match="Docking_Score"):
        export_pipeline(ds, tmp_path / "out.csv", input_path=tmp_path / "in.smi")
