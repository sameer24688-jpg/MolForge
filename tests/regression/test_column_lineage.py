"""P2.7 — derived-column lineage, staleness and export warnings."""

from __future__ import annotations

import pandas as pd

from rdkitai.core.config import get_config
from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.project import script_export
from rdkitai.project.report_export import export_bundle

SALTS = ["[Na+].[O-]c1ccccc1", "CC(=O)[O-].[Na+]", "CCO"]


def _dataset() -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": list(SALTS)}))


def test_compute_records_complete_lineage():
    ds = _dataset()
    REGISTRY.execute("compute_mw", ds, {})

    lineage = ds.lineage_for("MW")
    assert lineage is not None
    assert lineage.column == "MW"
    assert lineage.dataset_uid == ds.uid
    assert len(lineage.smiles_hash) == 64
    assert lineage.op == "compute_mw"
    assert lineage.params == {}
    assert lineage.stale is False

    assert ds.derived_columns == ["MW"]
    assert ds.stale_columns() == []
    assert ds.verify_lineage() == []


def test_transform_marks_stale_and_keeps_old_values():
    ds = _dataset()
    REGISTRY.execute("compute_mw", ds, {})
    before = ds.df["MW"].tolist()

    REGISTRY.execute("strip_salts", ds, {})

    assert ds.stale_columns() == ["MW"]
    lineage = ds.lineage_for("MW")
    assert lineage is not None and lineage.stale is True
    assert "strip_salts" in lineage.stale_reason
    # Invalidate keeps the old numbers; recompute is the opt-in policy.
    assert ds.df["MW"].tolist() == before
    assert "MW" in ds.verify_lineage()
    assert "MW" in ds.stale_warning()


def test_recompute_policy_refreshes_values():
    ds = _dataset()
    REGISTRY.execute("compute_mw", ds, {})
    before = ds.df["MW"].tolist()

    config = get_config()
    previous = config.lineage_on_transform
    config.lineage_on_transform = "recompute"
    try:
        REGISTRY.execute("strip_salts", ds, {})
    finally:
        config.lineage_on_transform = previous

    after = ds.df["MW"].tolist()
    assert after[0] != before[0]  # salt removed -> different MW
    assert after[1] != before[1]  # acetate neutralized -> different MW
    assert ds.stale_columns() == []
    assert ds.verify_lineage() == []
    assert [op.name for op in ds.history].count("compute_mw") == 2


def test_recompute_entries_keep_their_own_params():
    ds = _dataset()
    REGISTRY.execute("compute_logd", ds, {"pH": 6.5})

    config = get_config()
    previous = config.lineage_on_transform
    config.lineage_on_transform = "recompute"
    try:
        REGISTRY.execute("strip_salts", ds, {"neutralize": False})
    finally:
        config.lineage_on_transform = previous

    recomputed = [op for op in ds.history if op.name == "compute_logd"][-1]
    assert recomputed.input_params["pH"] == [6.5]
    transform = [op for op in ds.history if op.name == "strip_salts"][-1]
    assert transform.input_params == {"neutralize": False}


def test_filter_and_sort_preserve_lineage():
    ds = _dataset()
    REGISTRY.execute("compute_mw", ds, {})
    REGISTRY.execute(
        "filter_numeric_range", ds, {"column": "MW", "min": 0, "max": 1000}
    )
    assert ds.stale_columns() == []
    assert ds.verify_lineage() == []

    REGISTRY.execute("sort", ds, {"columns": "MW", "ascending": False})
    assert ds.stale_columns() == []
    assert ds.verify_lineage() == []


def test_direct_df_mutation_is_detected_by_the_hash_guard():
    ds = _dataset()
    REGISTRY.execute("compute_mw", ds, {})

    ds.df["SMILES"] = ["CCN"] * len(ds)

    # No op ran, so no flag was set — but the digest guard still sees it.
    assert ds.stale_columns() == []
    assert ds.verify_lineage() == ["MW"]


def test_drop_and_rename_maintain_lineage():
    ds = _dataset()
    REGISTRY.execute("compute_mw", ds, {})

    REGISTRY.execute("rename_column", ds, {"old": "MW", "new": "Mass"})
    assert ds.derived_columns == ["Mass"]
    lineage = ds.lineage_for("Mass")
    assert lineage is not None and lineage.column == "Mass" and lineage.op == "compute_mw"

    REGISTRY.execute("drop_columns", ds, {"columns": ["Mass"]})
    assert ds.derived_columns == []


def test_multi_column_lineage_and_export_warnings(tmp_path):
    ds = _dataset()
    REGISTRY.execute("compute_properties", ds, {})
    assert {"MolecularWeight", "CLogP", "TPSA", "Formula"} <= set(ds.derived_columns)

    REGISTRY.execute("strip_salts", ds, {})
    assert {"MolecularWeight", "CLogP"} <= set(ds.stale_columns())

    script = script_export.export_pipeline(ds, tmp_path / "out.csv")
    text = script.read_text(encoding="utf-8")
    assert "WARNING: stale derived columns" in text
    assert "MolecularWeight" in text

    result = export_bundle(ds, tmp_path / "bundle", with_html=True)
    assert "MolecularWeight" in result.stale_columns
    assert result.has_stale is True
    assert result.html is not None
    assert "Stale derived columns" in result.html.read_text(encoding="utf-8")
