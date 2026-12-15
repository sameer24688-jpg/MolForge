"""P3.1 — declared numeric bounds are enforced, not decorative."""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import ParamValidationError


def _ds() -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))


@pytest.mark.parametrize(
    "op,params",
    [
        ("compute_fingerprint", {"n_bits": 10**9}),
        ("compute_fingerprint", {"radius": 99}),
        ("cluster_butina", {"cutoff": 5.0}),
        ("filter_similarity", {"query": "CCO", "threshold": 2.0}),
        ("diversity_pick", {"n": 0}),
        ("compute_logd", {"pH": 42}),
        ("filter_numeric_range", {"column": "MW", "min": -1e12}),
    ],
)
def test_out_of_bounds_params_are_rejected(op: str, params: dict):
    with pytest.raises(ParamValidationError):
        REGISTRY.execute(op, _ds(), params)


def test_in_bounds_params_are_accepted():
    ds = _ds()
    REGISTRY.execute("compute_fingerprint", ds, {"n_bits": 4096, "radius": 3})
    REGISTRY.execute("filter_similarity", ds, {"query": "CCO", "threshold": 0.5})


def test_n_bits_bound_matches_the_fingerprint_spec():
    from rdkitai.engine.fp.spec import FingerprintSpec

    with pytest.raises(ValueError):
        FingerprintSpec(n_bits=10**9)
    with pytest.raises(ParamValidationError):
        REGISTRY.get("compute_fingerprint").validate_params({"n_bits": 10**9})
