"""Short vs audit CSV profiles.

The short table is what a colleague reads; the audit table is what reproduces a
number. Both must hold the same rows in the same order, and neither may
silently drop a column the user added themselves.
"""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_tabular import write_csv
from rdkitai.project.export_profiles import (
    AUDIT_COLUMN_PREFIX,
    profile_columns,
)
from rdkitai.project.report_export import export_bundle


def _scored_dataset() -> Dataset:
    ds = Dataset(
        pd.DataFrame({
            "SMILES": ["CCO", "c1ccccc1", "CCN"],
            "Name": ["a", "b", "c"],
            "Batch": ["x", "x", "y"],
        }),
        smiles_col="SMILES",
    )
    ds = REGISTRY.execute("compute_logd", ds, {"pH": [7.4]})
    return REGISTRY.execute("compute_compound_grade", ds, {})


def test_audit_profile_is_the_dataset_untouched():
    columns = list(_scored_dataset().columns)
    assert profile_columns(columns, "audit") == columns


def test_short_profile_drops_only_the_engine_audit_columns():
    columns = list(_scored_dataset().columns)
    short = profile_columns(columns, "short")
    assert not [name for name in short if name.startswith(AUDIT_COLUMN_PREFIX)]
    assert set(columns) - set(short) == {
        name for name in columns if name.startswith(AUDIT_COLUMN_PREFIX)
    }


def test_short_profile_keeps_user_columns_and_puts_the_scores_in_reading_order():
    columns = list(_scored_dataset().columns)
    short = profile_columns(columns, "short")
    assert short[0] == "SMILES"
    assert "Name" in short and "Batch" in short
    assert short.index("Compound_Grade") < short.index("Grade_Rationale")


def test_an_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match="unknown export profile"):
        profile_columns(["SMILES"], "everything")


def test_write_csv_projects_columns(tmp_path):
    ds = _scored_dataset()
    out = tmp_path / "short.csv"
    write_csv(ds, out, columns=["SMILES", "Name", "Compound_Grade"])
    frame = pd.read_csv(out, keep_default_na=False)
    assert list(frame.columns) == ["SMILES", "Name", "Compound_Grade"]
    assert len(frame) == len(ds)


def test_write_csv_projection_keeps_the_column_order_when_empty(tmp_path):
    out = tmp_path / "empty.csv"
    write_csv(Dataset(), out, columns=["SMILES", "Name"])
    assert out.read_text(encoding="utf-8").strip() == "SMILES,Name"


def test_bundle_writes_both_profiles_with_the_same_rows(tmp_path):
    ds = _scored_dataset()
    result = export_bundle(ds, tmp_path, with_html=False)
    assert result.csv.exists()
    assert result.csv_audit is not None and result.csv_audit.exists()
    short = pd.read_csv(result.csv, keep_default_na=False)
    audit = pd.read_csv(result.csv_audit, keep_default_na=False)
    assert len(short) == len(audit) == len(ds)
    assert short["SMILES"].tolist() == audit["SMILES"].tolist()
    assert not [c for c in short.columns if c.startswith(AUDIT_COLUMN_PREFIX)]
    assert [c for c in audit.columns if c.startswith(AUDIT_COLUMN_PREFIX)]


def test_bundle_can_skip_the_audit_file(tmp_path):
    result = export_bundle(_scored_dataset(), tmp_path, with_html=False, with_audit=False)
    assert result.csv_audit is None
    assert not (tmp_path / "results_full.csv").exists()
