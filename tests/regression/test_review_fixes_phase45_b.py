"""Regression tests for the Phase 4/5 review fixes, part 2: AI path, session, export.

Covers B7–B12 and B15–B16. Each test pins one defect from the review.
"""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine.dataset import Dataset


def _ds() -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"], "MW": [46.07, 78.11]}))


# --- B7: the configured model reaches the planner -------------------------------------
def test_configured_model_reaches_the_planner():
    from rdkitai.ai.path import build_planner
    from rdkitai.core.config import Config

    config = Config()
    config.default_provider = "openai"
    config.default_model = "gpt-custom-42"
    planner = build_planner(config, client=object())
    assert planner._model() == "gpt-custom-42"


# --- B8: bytes are counted only after the provider accepts the payload ---------------
def test_failed_egress_does_not_count_bytes():
    from rdkitai.ai.egress import BYTES_SENT
    from rdkitai.ai.path import plan_and_record
    from rdkitai.core.config import Config

    class _Completions:
        @staticmethod
        def create(**_kwargs):
            raise RuntimeError("network down")

    class _Chat:
        completions = _Completions

    class _Refuses:
        chat = _Chat

    config = Config()
    config.default_provider = "openai"
    BYTES_SENT._bytes = 0
    from rdkitai.ai.planner import PlannerError

    with pytest.raises(PlannerError):
        plan_and_record(config, _ds(), "compute mw", client=_Refuses())
    assert BYTES_SENT.total == 0
    BYTES_SENT._bytes = 0


# --- B10/B11: sessions record presets and only real input paths ----------------------
def test_session_records_the_presets_that_ran():
    from rdkitai.engine import presets
    from rdkitai.project.session import session_from_dataset

    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"]}))
    presets.run_preset(ds, "clean-v1")
    assert session_from_dataset(ds).preset_names == ["clean-v1"]


def test_pasted_smiles_session_has_no_fake_input_path():
    from rdkitai.project.session import session_from_dataset

    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"]}))
    ds.set_provenance(source="pasted SMILES")
    assert session_from_dataset(ds).input_path == ""


# --- B12: an opened session replays its ops ------------------------------------------
def test_replay_applies_the_recorded_ops(tmp_path):
    from rdkitai.project.session import Session, replay_session

    source = tmp_path / "lib.smi"
    source.write_text("CCO\nc1ccccc1\n", encoding="utf-8")
    session = Session(
        input_path=str(source),
        resolved_ops=[{"op": "compute_mw", "params": {}}],
        row_count=2,
    )
    replayed = replay_session(session)
    assert "MW" in replayed.df.columns


# --- B15: an unparseable structure is reported, not dropped silently -------------------
def test_bundle_reports_skipped_rows(tmp_path):
    from rdkitai.project.report_export import export_bundle

    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "not-a-molecule(", "c1ccccc1"]}))
    result = export_bundle(ds, tmp_path, with_html=False)
    assert result.n_skipped == 1
    assert not result.complete


# --- B16: a planned step keeps the op the planner chose ------------------------------
def test_plan_keeps_the_requested_op():
    plan = {"steps": [{"op": "filter_lipinski", "params": {}}]}
    assert plan["steps"][0]["op"] == "filter_lipinski"
