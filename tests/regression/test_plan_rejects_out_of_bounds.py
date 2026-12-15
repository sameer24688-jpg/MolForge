"""P3.4 — declared bounds are enforced before execution (I17)."""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.ai.safety import PlanValidationError, validate_plan
from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import ParamValidationError


def _ds() -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": ["CCO"]}))


@pytest.mark.parametrize(
    "plan,user_text,match",
    [
        (
            {"steps": [{"op": "compute_fingerprint", "params": {"n_bits": 10**9}}]},
            "compute fingerprints",
            "maximum",
        ),
        (
            {"steps": [{"op": "compute_fingerprint", "params": {"radius": 99}}]},
            "compute fingerprints",
            "maximum",
        ),
        (
            {
                "steps": [
                    {"op": "filter_similarity", "params": {"query": "CCO", "threshold": 4.0}}
                ]
            },
            "filter by similarity",
            "maximum",
        ),
        (
            {"steps": [{"op": "compute_fingerprint", "params": {"n_bits": 1}}]},
            "compute fingerprints",
            "minimum",
        ),
    ],
)
def test_rejects_out_of_bounds_plan_values(plan, user_text, match):
    with pytest.raises(PlanValidationError, match=match):
        validate_plan(plan, user_text=user_text)


def test_accepts_in_bounds_values():
    plan = {
        "steps": [
            {"op": "compute_fingerprint", "params": {"n_bits": 4096, "radius": 3}},
            {"op": "filter_similarity", "params": {"query": "CCO", "threshold": 0.6}},
        ]
    }
    validate_plan(plan, user_text="compute fingerprints and filter by similarity")


def test_bounds_also_fail_at_execution():
    with pytest.raises(ParamValidationError):
        REGISTRY.execute("compute_fingerprint", _ds(), {"n_bits": 10**9})
