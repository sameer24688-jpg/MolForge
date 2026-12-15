"""P1.2 — every industrial rule set has 20 positive + 20 negative fixtures.

Each fixture file's first 20 lines are positive (they trigger the rule set and
must be removed); the last 20 lines are negative (they must be kept). The
parametrised test asserts the exact hit counts and the survivors.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from rdkit import Chem

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.filters import ALL_RULE_SETS, SMARTS_RULE_SETS, smarts_alerts

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "filters"


@pytest.mark.parametrize("name", ALL_RULE_SETS)
def test_rule_set_exact_hit_counts(name: str):
    path = FIXTURES / f"{name}.smi"
    assert path.exists(), f"missing fixture {path}"
    smis = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(smis) >= 40, f"{name}: expected >=40 fixtures, got {len(smis)}"

    ds = Dataset(pd.DataFrame({"SMILES": smis}), smiles_col="SMILES")
    REGISTRY.execute(f"filter_{name}", ds, {})

    assert len(ds) == len(smis) - 20, f"{name}: expected 20 removals"
    # The last 20 fixtures are negatives and must survive, in order.
    assert ds.df["SMILES"].tolist() == smis[-20:]
    op = ds.history[-1]
    assert op.params["n_removed"] == 20


@pytest.mark.parametrize("name", sorted(SMARTS_RULE_SETS))
def test_smarts_fixtures_are_diverse(name: str):
    """Regression for the review finding: nitro-only fixtures could pass.

    Positives must be pairwise distinct AND collectively cover >= 3 distinct
    alert patterns, and every negative must be clean for this rule set.
    """
    path = FIXTURES / f"{name}.smi"
    smis = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(smis) >= 40
    assert len(set(smis[:20])) == 20, f"{name}: duplicate positives"
    assert len(set(smis[20:])) == 20, f"{name}: duplicate negatives"

    patterns: set[str] = set()
    for smi in smis[:20]:
        patterns.update(smarts_alerts(name, Chem.MolFromSmiles(smi)))
    assert len(patterns) >= 3, f"{name}: only {len(patterns)} distinct alert patterns covered"

    for smi in smis[20:]:
        assert smarts_alerts(name, Chem.MolFromSmiles(smi)) == [], f"{name}: negative hits: {smi}"
