"""Regression tests for the Phase 3 review fixes (P3.2, P3.4, P3.5).

Each test pins one defect that was found in review, so it cannot silently return.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from rdkitai.ai.safety import PlanValidationError, validate_plan
from rdkitai.cli import main
from rdkitai.core import config as config_mod
from rdkitai.core import usage
from rdkitai.engine import REGISTRY, presets
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.executor import CancelledError, set_cancel_predicate


@pytest.fixture
def usage_log(tmp_path, monkeypatch):
    target = tmp_path / "usage.jsonl"
    monkeypatch.setattr(usage, "is_enabled", lambda: True)
    monkeypatch.setattr(usage, "usage_path", lambda: target)
    return target


def test_config_file_enables_telemetry_on_cli_start(tmp_path, monkeypatch):
    """config.json must take effect; previously reload_config() was never called."""
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"usage_telemetry": True}), encoding="utf-8")
    monkeypatch.setattr(config_mod, "_CONFIG_PATH", cfg)
    monkeypatch.setattr(config_mod, "_app_config", config_mod.Config())
    try:
        assert main(["usage", "--report"]) == 0
        assert config_mod.get_config().usage_telemetry is True
    finally:
        config_mod._app_config = config_mod.Config()


def test_malformed_config_falls_back_to_defaults(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "config.json"
    cfg.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(config_mod, "_CONFIG_PATH", cfg)
    monkeypatch.setattr(config_mod, "_app_config", config_mod.Config())
    assert main(["usage", "--report"]) == 0
    assert config_mod.get_config().usage_telemetry is False


def test_cancelled_run_is_recorded_as_cancelled(usage_log):
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"] * 50}))
    set_cancel_predicate(lambda: True)
    try:
        with pytest.raises(CancelledError):
            REGISTRY.execute("compute_mw", ds, {})
    finally:
        set_cancel_predicate(None)
    events = usage.read_events(usage_log)
    assert events[-1]["op"] == "compute_mw"
    assert events[-1]["cancelled"] is True


def test_dataset_rows_is_the_input_size(usage_log):
    """A row-reducing op must log the rows it received, not the rows it kept."""
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "CCO", "CCO", "c1ccccc1"]}))
    REGISTRY.execute("dedupe", ds, {})
    assert len(ds) == 2
    assert usage.read_events(usage_log)[-1]["dataset_rows"] == 4


def test_preset_cycle_is_a_preset_error(tmp_path, monkeypatch):
    """A self-including preset must fail with PresetError, not RecursionError."""
    (tmp_path / "loop-v1.yaml").write_text(
        "name: loop-v1\nversion: 1\nsteps:\n  - preset: loop-v1\n", encoding="utf-8"
    )
    monkeypatch.setattr(presets, "_PRESET_DIR", tmp_path)
    presets._load_all.cache_clear()
    try:
        with pytest.raises(presets.PresetError, match="preset cycle detected: loop-v1"):
            presets.resolve("loop-v1")
    finally:
        presets._load_all.cache_clear()


def test_plan_rejects_unknown_parameter_before_execution():
    plan = {"steps": [{"op": "compute_mw", "params": {"bogus": 1}}]}
    with pytest.raises(PlanValidationError, match="unknown parameter"):
        validate_plan(plan, user_text="compute mw")


def test_plan_rejects_missing_required_parameter_before_execution():
    plan = {"steps": [{"op": "filter_similarity", "params": {"threshold": 0.5}}]}
    with pytest.raises(PlanValidationError, match="missing required parameter"):
        validate_plan(plan, user_text="filter by similarity")
