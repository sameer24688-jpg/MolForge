"""P3.2 — presets expand to explicit ops before execution (D4)."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY, presets
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_molecular import read_smiles
from rdkitai.project.script_export import export_pipeline

CLEAN = ["sanitize", "strip_salts", "filter_valid", "dedupe"]

TRIAGE = [
    *CLEAN,
    "compute_mw",
    "compute_logp",
    "compute_tpsa",
    "compute_hbd",
    "compute_hba",
    "compute_rotatablebonds",
    "compute_qed",
    "compute_fsp3",
    "compute_ringcount",
    "compute_formula",
    "compute_murckoscaffold",
    "compute_logd",
    "filter_lipinski",
    "filter_veber",
    "filter_pains",
]

ANALOG = [
    *CLEAN,
    "compute_fingerprint",
    "similarity_search",
    "filter_similarity",
    "sort",
]

SCREEN = [
    *CLEAN,
    "compute_mw",
    "compute_logp",
    "compute_tpsa",
    "compute_hbd",
    "compute_hba",
    "compute_rotatablebonds",
    "compute_qed",
    "compute_fsp3",
    "compute_ringcount",
    "compute_sa_score",
    "compute_logd",
    "compute_cns_mpo",
    "compute_bbb_score",
    "compute_cns_profile",
    "compute_chem_class",
    "flag_structural_alerts",
    "compute_compound_grade",
    "assess_docking_readiness",
]

_INPUTS = {
    "clean-v1": {},
    "triage-v1": {},
    "analog-v1": {"query": "CCO"},
    "screen-v1": {},
}


def test_presets_are_versioned_and_named():
    assert presets.names() == ["analog-v1", "clean-v1", "screen-v1", "triage-v1"]
    for name in presets.names():
        preset = presets.get_preset(name)
        assert preset.version == 1
        assert preset.row_preserving is True


@pytest.mark.parametrize(
    "name,expected",
    [
        ("clean-v1", CLEAN),
        ("triage-v1", TRIAGE),
        ("screen-v1", SCREEN),
        ("analog-v1", ANALOG),
    ],
)
def test_presets_resolve_to_explicit_ops(name: str, expected: list[str]):
    steps = presets.resolve(name, **_INPUTS[name])
    assert [op for op, _ in steps] == expected


def test_renaming_a_preset_cannot_change_behaviour():
    """Resolution depends on the steps, never on the name."""
    original = presets.get_preset("clean-v1")
    renamed = replace(original, name="something-else-v1")
    assert renamed.resolve() == original.resolve()


def test_resolved_params_are_fully_expanded():
    steps = dict(presets.resolve("analog-v1", query="CCO"))
    assert steps["strip_salts"]["neutralize"] is True
    assert steps["similarity_search"]["query"] == "CCO"
    assert steps["similarity_search"]["preset"] == "ECFP4-2048"
    assert steps["filter_similarity"]["threshold"] == 0.7
    assert steps["sort"] == {"columns": ["Similarity"], "ascending": False}
    for params in steps.values():
        assert "$" not in repr(params)


def test_presets_contain_no_row_producing_ops():
    for name in presets.names():
        for op_name, _ in presets.resolve(name, **_INPUTS[name]):
            assert REGISTRY.get(op_name).row_producing is False, (name, op_name)


def test_unknown_op_in_a_preset_aborts():
    from rdkitai.engine.presets import Preset, PresetStep

    bad = Preset(
        name="bad-v1",
        steps=(PresetStep(op="not_an_op"),),
    )
    with pytest.raises(presets.PresetError, match="unknown op"):
        bad.resolve()


def test_row_producing_op_in_a_preset_aborts():
    from rdkitai.engine.presets import Preset, PresetStep

    bad = Preset(
        name="bad-v1",
        steps=(PresetStep(op="rgroup_decompose", params={"core_smarts": "c1ccccc1"}),),
    )
    with pytest.raises(presets.PresetError, match="row-producing"):
        bad.resolve()


def test_unknown_step_parameter_aborts():
    """A typo in a preset step must fail closed, never be silently ignored."""
    from rdkitai.engine.presets import Preset, PresetStep

    bad = Preset(
        name="bad-v1",
        steps=(PresetStep(op="strip_salts", params={"neutralise": True}),),
    )
    with pytest.raises(presets.PresetError, match="unknown parameter"):
        bad.resolve()


def test_missing_input_aborts_before_any_execution():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))
    before = ds.df.copy()
    with pytest.raises(presets.PresetError, match="requires input 'query'"):
        presets.run_preset(ds, "analog-v1")
    assert ds.history == ()
    assert ds.df.equals(before)


def test_invalid_step_params_abort_the_whole_preset():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"]}))
    with pytest.raises(presets.PresetError):
        presets.run_preset(ds, "analog-v1", query="CCO", threshold=5.0)
    assert ds.history == ()


def test_history_records_preset_and_resolved_ops():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "CCO", "c1ccccc1"]}))
    presets.run_preset(ds, "clean-v1")
    assert [entry.name for entry in ds.history] == CLEAN
    first = ds.history[0]
    assert first.params["preset"] == "clean-v1"
    assert first.params["preset_version"] == 1
    assert [step["op"] for step in first.params["resolved_ops"]] == CLEAN


def test_preset_run_reaches_the_expected_columns():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))
    presets.run_preset(ds, "triage-v1")
    for column in ("MW", "LogP", "LogD_pH7.4", "QED", "MurckoScaffold"):
        assert column in ds.df.columns


def test_pipeline_from_a_preset_run_contains_the_expanded_ops(tmp_path):
    source = tmp_path / "input.smi"
    source.write_text("CCO\nCCO\nc1ccccc1\n[Na+].[O-]c1ccccc1\n", encoding="utf-8")
    ds = read_smiles(source).dataset
    presets.run_preset(ds, "clean-v1")
    script = export_pipeline(ds, tmp_path / "out.csv", input_path=source).read_text(
        encoding="utf-8"
    )
    for op_name in CLEAN:
        assert f"op {op_name}" in script
    assert "op preset" not in script
