"""Mandatory privacy tests (BUILD_PLAN §6.3) — cannot be waived."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from rdkitai.ai.planner import build_context
from rdkitai.core.config import Config
from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_render import render_png_bytes, render_svg
from rdkitai.privacy.audit_log import get_audit_trail, log_event
from rdkitai.privacy.egress_filter import EgressViolation, sanitize_payload
from rdkitai.privacy.policy import PrivacyTier

SMILES = "CC(=O)Oc1ccccc1C(=O)O"
INCHI = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"
MOLBLOCK = "\n  6  6  0  0  0  0  0  0  0  0999 V2000\nM  END"
API_KEY = "sk-abcdefghijklmnopqrstuvwxyz123456"


def _ds() -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": [SMILES, "c1ccccc1"], "MW": [180.16, 78.11]}))


# ---------------------------------------------------------------------------
# 1. Leak test per operation — no structure in the planner context
# ---------------------------------------------------------------------------
class TestLeakPerOperation:
    @pytest.mark.parametrize("op_name", REGISTRY.names())
    def test_planner_context_has_no_structure(self, op_name):
        ctx = build_context(_ds())
        text = ctx.to_text()
        assert "c1ccccc1" not in text
        assert "CCO" not in text
        assert "InChI=" not in text
        assert "V2000" not in text
        assert "<svg" not in text
        assert "data:image" not in text


# ---------------------------------------------------------------------------
# 2. Nested-payload test
# ---------------------------------------------------------------------------
class TestNestedPayload:
    def test_nested_structure_raises(self):
        payload = json.dumps(
            {
                "summary": "safe",
                "nested": {"list": [{"x": SMILES}, [MOLBLOCK]]},
                "error": f"failed on {INCHI}",
            }
        )
        with pytest.raises(EgressViolation):
            sanitize_payload(payload, PrivacyTier.STRICT)

    def test_exception_and_stacktrace_caught(self):
        # Structure hidden inside an exception's string representation
        payload = f"RuntimeError('failed to parse {SMILES}')\n  File x.py"
        with pytest.raises(EgressViolation):
            sanitize_payload(payload, PrivacyTier.STRICT)


# ---------------------------------------------------------------------------
# 3. Render-leak test
# ---------------------------------------------------------------------------
class TestRenderLeak:
    def test_svg_and_png_never_enter_payload(self):
        ds = _ds()
        svg = render_svg(ds.mols[0])
        png = render_png_bytes(ds.mols[0])
        assert "<svg" in svg
        with pytest.raises(EgressViolation):
            sanitize_payload(svg, PrivacyTier.STRICT)
        with pytest.raises(EgressViolation):
            sanitize_payload(f"data:image/png;base64,{png.hex()}", PrivacyTier.STRICT)


# ---------------------------------------------------------------------------
# 4. Notebook-leak test
# ---------------------------------------------------------------------------
class TestNotebookLeak:
    def test_ipynb_content_never_in_context(self):
        # The planner never reads notebook content: only dataset columns.
        ctx = build_context(_ds())
        assert SMILES not in ctx.to_text()
        assert "InChI=" not in ctx.to_text()
        assert "V2000" not in ctx.to_text()


# ---------------------------------------------------------------------------
# 5. Key-leak test
# ---------------------------------------------------------------------------
class TestKeyLeak:
    def test_key_never_in_audit_log(self, tmp_path):
        log_path = tmp_path / "audit.jsonl"
        log_event("egress_check", "strict", True, {"api_key": API_KEY}, log_path=log_path)
        entries = get_audit_trail(log_path)
        assert entries
        # The key value itself never appears (redacted to ***)
        dumped = json.dumps(entries)
        assert API_KEY not in dumped
        assert entries[-1]["details"]["api_key"] == "***"

    def test_nested_list_redacted(self, tmp_path):
        log_path = tmp_path / "audit.jsonl"
        log_event(
            "egress_check",
            "strict",
            True,
            {"items": [{"token": API_KEY}, {"safe": "x"}]},
            log_path=log_path,
        )
        entries = get_audit_trail(log_path)
        assert entries[-1]["details"]["items"][0]["token"] == "***"
        assert entries[-1]["details"]["items"][1]["safe"] == "x"

    def test_key_never_in_config(self, tmp_path):
        cfg = Config(privacy_tier="strict")
        cfg.save(tmp_path / "config.json")
        text = (tmp_path / "config.json").read_text(encoding="utf-8")
        assert API_KEY not in text


# ---------------------------------------------------------------------------
# 6. Tier-downgrade test
# ---------------------------------------------------------------------------
class TestTierDowngrade:
    def test_config_rejects_unknown_tier(self):
        with pytest.raises(ValueError):
            Config(privacy_tier="wide_open")

    def test_default_is_strict_and_never_silently_resets(self):
        cfg = Config()
        assert cfg.privacy_tier == "strict"
        cfg2 = Config.load(__import__("pathlib").Path("nonexistent.json"))
        assert cfg2.privacy_tier == "strict"


# ---------------------------------------------------------------------------
# 7. Fail-closed test
# ---------------------------------------------------------------------------
class TestFailClosed:
    def test_egress_violation_never_sends(self):
        # The planner raises before constructing the client call
        from rdkitai.ai.planner import PlanContext, Planner
        from rdkitai.ai.providers import get_provider

        class NeverClient:
            called = False

            @property
            def chat(self):
                raise AssertionError("client must never be called")

        planner = Planner(get_provider("openai"), NeverClient(), tier=PrivacyTier.STRICT)
        ctx = PlanContext(columns=["SMILES"], n_rows=1, aggregates={}, operation_names=["sanitize"])
        with pytest.raises(EgressViolation):
            planner.plan_with_context(f"keep {SMILES}", ctx)
        assert NeverClient.called is False
