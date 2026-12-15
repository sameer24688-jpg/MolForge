"""Tests for the AI planner layer (all network calls mocked)."""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.ai.doom_loop_detector import DoomLoopDetector
from rdkitai.ai.planner import Planner, PlannerError, ZdrViolation, build_context
from rdkitai.ai.providers import get_provider, list_providers
from rdkitai.ai.safety import PlanValidationError, validate_plan
from rdkitai.ai.schemas import PlanSchemaError, validate_plan_json
from rdkitai.engine.dataset import Dataset
from rdkitai.privacy.egress_filter import EgressViolation
from rdkitai.privacy.policy import PrivacyTier


class FakeResponse:
    def __init__(self, content: str, zdr: bool | None = None) -> None:
        self.choices = [type("Choice", (), {"message": type("Msg", (), {"content": content})()})()]
        self.provider = {"zdr": zdr} if zdr is not None else None


class FakeCompletions:
    def __init__(self, content: str, zdr: bool | None = None) -> None:
        self.content = content
        self.zdr = zdr
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(self.content, self.zdr)


class FakeClient:
    def __init__(self, content: str, zdr: bool | None = None) -> None:
        self.chat = type("Chat", (), {"completions": FakeCompletions(content, zdr)})()


GOOD_PLAN = {"steps": [{"op": "sanitize", "params": {}, "why": "clean"}]}


def _ds() -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"], "MW": [46.07, 78.11]}))


class TestProviders:
    def test_lists_providers(self):
        names = list_providers()
        assert "openrouter" in names
        assert "ollama" in names

    def test_no_pymol_import(self):
        import sys

        assert not any(m.startswith("pymol") for m in sys.modules if "rdkitai.ai" in m)

    def test_effective_base_url(self):
        p = get_provider("openrouter")
        assert p.effective_base_url().endswith("/v1")

    def test_anthropic_provider_routes_to_messages_api(self):
        from rdkitai.ai.path import build_planner
        from rdkitai.core.config import Config

        class _Messages:
            def create(self, **kwargs):
                self.kwargs = kwargs
                message = type("Message", (), {"content": '{"steps": []}'})()
                choice = type("Choice", (), {"message": message})()
                return type("Response", (), {"choices": [choice], "provider": None})()

        client = type("Client", (), {"messages": _Messages()})()
        config = Config(default_provider="anthropic")
        planner = build_planner(config, client=client)
        plan = planner.plan("clean", _ds())
        assert plan == {"steps": []}


class TestSafety:
    def test_unknown_op_raises(self):
        with pytest.raises(PlanValidationError, match="unknown op"):
            validate_plan({"steps": [{"op": "not_an_op", "params": {}}]})

    def test_eleven_op_plan_raises(self):
        steps = [{"op": "sanitize", "params": {}}] * 11
        with pytest.raises(PlanValidationError, match="MAX_COMMANDS"):
            validate_plan({"steps": steps})

    def test_valid_plan_passes(self):
        validate_plan(GOOD_PLAN)


class TestSchemas:
    def test_valid_plan(self):
        validate_plan_json(GOOD_PLAN)

    def test_missing_steps_raises(self):
        with pytest.raises(PlanSchemaError):
            validate_plan_json({"nope": 1})


class TestBuildContext:
    def test_excludes_structural_columns(self):
        ctx = build_context(_ds())
        assert "SMILES" not in ctx.columns
        assert "MW" in ctx.columns
        assert ctx.n_rows == 2

    def test_text_contains_no_smiles(self):
        ctx = build_context(_ds())
        assert "CCO" not in ctx.to_text()
        assert "c1ccccc1" not in ctx.to_text()

    def test_numeric_string_column_passes_egress(self):
        # Regression: aggregate formatting like "FragmentID=..." must not trip
        # the structural-data tripwire.
        from rdkitai.privacy.egress_filter import sanitize_payload

        ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"], "FragmentID": ["101", "201"]}))
        ctx = build_context(ds)
        sanitize_payload(ctx.to_text(), PrivacyTier.STRICT)

    def test_out_of_core_dataset_is_not_materialised(self, tmp_path):
        """A schema summary must not pull a chunked store into memory (P6.1)."""
        from rdkitai.engine.io_molecular import read_smiles

        lib = tmp_path / "library.smi"
        lib.write_text("CCO\n" * 50 + "c1ccccc1\n" * 50, encoding="utf-8")
        ds = read_smiles(lib, out_of_core=True).dataset
        assert ds.out_of_core

        ctx = build_context(ds)
        assert ds.out_of_core, "build_context materialised the out-of-core store"
        assert ctx.n_rows == 100

    def test_aggregates_match_in_memory_values(self, tmp_path):
        from rdkitai.engine.io_tabular import read_csv

        path = tmp_path / "library.csv"
        path.write_text("SMILES,MW\nCCO,46.07\nc1ccccc1,78.11\n", encoding="utf-8")
        ds = read_csv(path, out_of_core=True).dataset
        assert ds.out_of_core
        assert build_context(ds).aggregates == {
            "MW": {"mean": 62.09, "min": 46.07, "max": 78.11}
        }
        assert ds.out_of_core


class TestPlanner:
    def test_returns_valid_plan_with_mocked_client(self):
        client = FakeClient('{"steps": [{"op": "sanitize", "params": {}, "why": "x"}]}')
        planner = Planner(get_provider("openrouter"), client, tier=PrivacyTier.STRICT)
        plan = planner.plan("clean these molecules", _ds())
        assert plan["steps"][0]["op"] == "sanitize"

    def test_egress_violation_blocks(self):
        # The payload is assembled from schema-only context, so this verifies the
        # planner refuses to send when a structural token sneaks into the prompt.
        client = FakeClient('{"steps": []}')
        planner = Planner(get_provider("openai"), client, tier=PrivacyTier.STRICT)
        from rdkitai.ai.planner import PlanContext

        ctx = PlanContext(
            columns=["SMILES"],
            n_rows=1,
            aggregates={},
            operation_names=["sanitize"],
        )
        with pytest.raises(EgressViolation):
            planner.plan_with_context("keep CCO", ctx)

    def test_zdr_blocked(self):
        client = FakeClient('{"steps": []}', zdr=False)
        planner = Planner(get_provider("openrouter"), client, tier=PrivacyTier.STRICT)
        with pytest.raises(ZdrViolation):
            planner.plan("clean", _ds())

    def test_malformed_json_recoverable_error(self):
        client = FakeClient("not json at all")
        planner = Planner(get_provider("openai"), client, tier=PrivacyTier.STRICT)
        with pytest.raises(PlannerError, match="malformed JSON"):
            planner.plan("clean", _ds())


class TestDoomLoop:
    def test_three_identical_plans_trigger(self):
        detector = DoomLoopDetector(threshold=3)
        plan = {"steps": [{"op": "sanitize", "params": {}}]}
        assert detector.check(plan) is False
        assert detector.check(plan) is False
        assert detector.check(plan) is True

    def test_different_plans_do_not_trigger(self):
        detector = DoomLoopDetector(threshold=3)
        assert detector.check({"steps": [{"op": "sanitize", "params": {}}]}) is False
        assert detector.check({"steps": [{"op": "dedupe", "params": {}}]}) is False
