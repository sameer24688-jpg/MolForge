"""P3.4 / I17 — a plan may never carry a file path or a live object."""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.ai.planner import Planner, build_context
from rdkitai.ai.providers import get_provider
from rdkitai.ai.safety import PlanValidationError, validate_plan
from rdkitai.engine.dataset import Dataset
from rdkitai.privacy.policy import PrivacyTier


def _ds() -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": ["CCO"], "MW": [46.07]}))


def test_rejects_ui_only_salt_list():
    plan = {"steps": [{"op": "strip_salts", "params": {"salt_list": ["CC(=O)O"]}}]}
    with pytest.raises(PlanValidationError, match="may never come from a plan"):
        validate_plan(plan, user_text="strip the salts")


@pytest.mark.parametrize(
    "value",
    ["/tmp/salts.smi", r"C:\data\library.sdf", "~/salts.csv", "library.smi", "../in.csv"],
)
def test_rejects_path_like_values(value: str):
    plan = {"steps": [{"op": "add_constant_column", "params": {"column": "src", "value": value}}]}
    with pytest.raises(PlanValidationError, match="file path"):
        validate_plan(plan, user_text="add a constant column with the source file")


def test_rejects_paths_nested_in_lists():
    plan = {
        "steps": [{"op": "add_constant_column", "params": {"column": "src", "value": ["a.csv"]}}]
    }
    with pytest.raises(PlanValidationError, match="file path"):
        validate_plan(plan, user_text="add a constant column")


def test_rejects_object_parameters():
    plan = {"steps": [{"op": "merge_datasets", "params": {"dataset": _ds()}}]}
    with pytest.raises(PlanValidationError, match="live Python object"):
        validate_plan(plan, user_text="merge datasets")


def test_rejects_a_dataset_key_even_when_json_typed():
    plan = {"steps": [{"op": "merge_datasets", "params": {"dataset": "other"}}]}
    with pytest.raises(PlanValidationError, match="live Python object"):
        validate_plan(plan, user_text="merge datasets")


def test_smarts_with_stereo_slashes_is_not_a_path():
    plan = {"steps": [{"op": "substructure_match", "params": {"smarts": "C/C=C/C"}}]}
    validate_plan(plan, user_text="substructure match on stereo alkenes")


def test_planner_passes_the_prompt_to_safety():
    class FakeCompletions:
        def create(self, **_kwargs):
            message = type(
                "Msg", (), {"content": '{"steps": [{"op": "compute_kappa1", "params": {}}]}'}
            )()
            return type("Resp", (), {"choices": [type("C", (), {"message": message})()]})()

    client = type("Client", (), {"chat": type("Chat", (), {"completions": FakeCompletions()})()})()
    planner = Planner(get_provider("openai"), client, tier=PrivacyTier.STRICT)

    with pytest.raises(PlanValidationError, match="advanced op"):
        planner.plan("tidy up the table", _ds())

    plan = planner.plan("compute kappa1 for each molecule", _ds())
    assert plan["steps"][0]["op"] == "compute_kappa1"


def test_planner_context_lists_routine_ops_only():
    ctx = build_context(_ds())
    assert "compute_mw" in ctx.operation_names
    assert "compute_kappa1" not in ctx.operation_names
    assert "cluster_butina" not in ctx.operation_names
