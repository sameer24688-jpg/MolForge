"""P2.6 — uniform failure triage: parse, standardization and filter failures."""

from __future__ import annotations

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset

#: Three unparseable SMILES + two inorganic-only (unstandardizable) rows.
MIXED = [
    "not-a-smiles",
    "C1CC",
    "xyz",
    "[Na+].[Cl-]",
    "[Mg+2].[Cl-].[Cl-]",
]


def test_three_parse_and_two_standardize_failures():
    ds = Dataset(pd.DataFrame({"SMILES": list(MIXED)}))
    REGISTRY.execute("strip_salts", ds, {})

    op = ds.history[-1]
    assert op.name == "strip_salts"
    assert op.params["n_failed"] == 5
    assert op.params["n_failure_records"] == 5
    assert op.params["failures_truncated"] is False
    assert op.params["failures_by_stage"] == {"parse": 3, "standardize": 2}

    failures = op.params["failures"]
    assert len(failures) == 5
    assert [entry["row_id"] for entry in failures] == ds.row_ids
    assert [entry["smiles"] for entry in failures] == MIXED
    assert [entry["stage"] for entry in failures] == [
        "parse",
        "parse",
        "parse",
        "standardize",
        "standardize",
    ]
    assert all(entry["reason"] for entry in failures)
    assert all(entry["op"] == "strip_salts" for entry in failures)


def test_failure_records_are_capped_with_full_counts():
    ds = Dataset(pd.DataFrame({"SMILES": ["not-a-smiles"] * 6_000}))
    REGISTRY.execute("strip_salts", ds, {})

    params = ds.history[-1].params
    assert params["n_failed"] == 6_000
    assert params["n_failure_records"] == 6_000
    assert len(params["failures"]) == 5_000
    assert params["failures_truncated"] is True
    assert params["failures_by_stage"] == {"parse": 6_000}


def test_filter_removals_are_triaged(tmp_path):
    ds = Dataset(pd.DataFrame({"SMILES": ["not-a-smiles", "CCO"]}))
    REGISTRY.execute("filter_valid", ds, {})

    op = ds.history[-1]
    assert op.params["n_removed"] == 1
    failures = op.params["failures"]
    assert len(failures) == 1
    assert failures[0]["row_id"] == 0
    assert failures[0]["smiles"] == "not-a-smiles"
    assert failures[0]["stage"] == "filter"
    assert failures[0]["reason"]


def test_failures_export_to_csv(tmp_path):
    ds = Dataset(pd.DataFrame({"SMILES": list(MIXED)}))
    REGISTRY.execute("strip_salts", ds, {})

    target = tmp_path / "run.failures.csv"
    assert ds.export_failures(target) == 5

    table = pd.read_csv(target)
    assert list(table.columns) == ["op", "row_id", "smiles", "stage", "reason"]
    assert len(table) == 5
    assert set(table["op"]) == {"strip_salts"}
    assert set(table["stage"]) == {"parse", "standardize"}
