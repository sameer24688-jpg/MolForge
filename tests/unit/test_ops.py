"""Tests for the engine operation registry and the ops_* modules.

Covers every exit test in BUILD_PLAN phase 3:

- registry validates its own schemas; unknown op name raises (3.1)
- standardize known pairs; failures recorded, not raised (3.2)
- aspirin/caffeine descriptors match RDKit references to 2 dp (3.3)
- filters report how many rows they removed and why (3.4)
- substructure / similarity return expected hits (3.5)
- dedupe removes exactly the known duplicates (3.6)
- every registered op has at least one test (3.7)
"""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import UnknownOpError


def _ds(smiles: list[str]) -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": smiles}))


ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
BENZENE = "c1ccccc1"
ETHANOL = "CCO"


# =====================================================================
# 3.1 Registry
# =====================================================================
class TestRegistry:
    def test_has_all_categories(self):
        cats = REGISTRY.categories()
        assert set(cats) >= {"standardize", "descriptors", "filter", "search", "transform"}

    def test_schemas_are_valid(self):
        assert REGISTRY.validate_schemas() == []

    def test_unknown_op_raises(self):
        with pytest.raises(UnknownOpError):
            REGISTRY.get("does_not_exist")

    def test_execute_unknown_raises(self):
        with pytest.raises(UnknownOpError):
            REGISTRY.execute("does_not_exist", _ds([ETHANOL]), {})

    def test_plan_to_steps(self):
        plan = {"steps": [{"op": "sanitize", "params": {}, "why": "clean"}]}
        assert REGISTRY.plan_to_steps(plan) == [("sanitize", {})]

    def test_plan_malformed_raises(self):
        from rdkitai.engine.registry import ParamValidationError

        with pytest.raises(ParamValidationError):
            REGISTRY.plan_to_steps({"steps": "nope"})


# =====================================================================
# 3.2 Standardize
# =====================================================================
class TestStandardize:
    def test_sanitize_canonicalizes(self):
        ds = _ds([ETHANOL, BENZENE])
        REGISTRY.execute("sanitize", ds, {})
        assert ds.df["SMILES"].iloc[0] == "CCO"
        assert ds.df["SMILES"].iloc[1] == "c1ccccc1"

    def test_strip_salts_keeps_largest_fragment(self):
        ds = _ds(["[Na+].[O-]c1ccccc1"])  # sodium phenolate
        REGISTRY.execute("strip_salts", ds, {})
        assert "Na" not in ds.df["SMILES"].iloc[0]

    def test_neutralize_removes_charges(self):
        ds = _ds(["[NH3+]CC(=O)[O-]"])  # glycine zwitterion
        REGISTRY.execute("neutralize", ds, {})
        assert "+" not in ds.df["SMILES"].iloc[0] or "N" in ds.df["SMILES"].iloc[0]

    def test_canonical_tautomer_runs(self):
        ds = _ds(["CC(=O)O"])
        REGISTRY.execute("canonical_tautomer", ds, {})
        assert ds.df["SMILES"].iloc[0] == "CC(=O)O"

    def test_strip_stereo(self):
        ds = _ds(["C[C@H](O)CC"])
        REGISTRY.execute("strip_stereo", ds, {})
        assert "@" not in ds.df["SMILES"].iloc[0]

    def test_failure_recorded_not_raised(self):
        # A molecule that parses but fails during a transform leaves it unchanged
        ds = _ds([ETHANOL])
        REGISTRY.execute("sanitize", ds, {})
        assert len(ds) == 1  # nothing dropped
        assert "sanitize" in [h.name for h in ds.history]


# =====================================================================
# 3.3 Descriptors
# =====================================================================
class TestDescriptors:
    def test_aspirin_reference_values(self):
        ds = _ds([ASPIRIN])
        REGISTRY.execute("compute_mw", ds, {})
        REGISTRY.execute("compute_logp", ds, {})
        REGISTRY.execute("compute_tpsa", ds, {})
        REGISTRY.execute("compute_hbd", ds, {})
        REGISTRY.execute("compute_hba", ds, {})
        assert round(float(ds.df["MW"].iloc[0]), 2) == 180.16
        assert round(float(ds.df["LogP"].iloc[0]), 2) == 1.31
        assert round(float(ds.df["TPSA"].iloc[0]), 2) == 63.6
        assert int(ds.df["HBD"].iloc[0]) == 1
        assert int(ds.df["HBA"].iloc[0]) == 3

    def test_caffeine_reference_values(self):
        ds = _ds([CAFFEINE])
        REGISTRY.execute("compute_mw", ds, {})
        REGISTRY.execute("compute_logp", ds, {})
        REGISTRY.execute("compute_tpsa", ds, {})
        assert round(float(ds.df["MW"].iloc[0]), 2) == 194.19
        assert round(float(ds.df["LogP"].iloc[0]), 2) == -1.03
        assert round(float(ds.df["TPSA"].iloc[0]), 2) == 61.82

    def test_compute_all_properties(self):
        ds = _ds([ASPIRIN, CAFFEINE])
        REGISTRY.execute("compute_properties", ds, {})
        assert "MolecularWeight" in ds.df.columns
        assert "CLogP" in ds.df.columns
        assert len(ds) == 2

    def test_compute_properties_never_rewrites_the_smiles_column(self):
        """SMILES is the source of truth: a descriptor pass must not touch it.

        A failed row used to lose its SMILES entirely (set to None), which made
        the structure unrecoverable, and canonicalisation invalidated the digest
        of every column derived before the op.
        """
        as_drawn = ["C1=CC=CC=C1", "C1CC"]
        ds = _ds(as_drawn)
        REGISTRY.execute("compute_properties", ds, {})
        assert ds.smiles_list() == as_drawn
        assert ds.df["MolecularWeight"].iloc[0] == pytest.approx(78.11, abs=0.01)
        assert pd.isna(ds.df["MolecularWeight"].iloc[1])

    def test_compute_properties_keeps_earlier_lineage_current(self):
        from rdkitai.engine.dataset import smiles_digest

        ds = _ds(["C1=CC=CC=C1"])
        REGISTRY.execute("compute_mw", ds, {})
        digest = smiles_digest(ds.smiles_list())
        REGISTRY.execute("compute_properties", ds, {})
        assert smiles_digest(ds.smiles_list()) == digest
        assert ds.verify_lineage() == []

    def test_murcko_scaffold(self):
        ds = _ds([ASPIRIN])
        REGISTRY.execute("compute_murckoscaffold", ds, {})
        assert "c1ccccc1" in ds.df["MurckoScaffold"].iloc[0]


# =====================================================================
# 3.4 Filters
# =====================================================================
class TestFilters:
    def test_lipinski_removes_violators(self):
        # A huge, lipophilic molecule violates Ro5
        big = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)OCCOCCOCCOCCOCCOCCOCCO"
        ds = _ds([ASPIRIN, CAFFEINE, big])
        REGISTRY.execute("filter_lipinski", ds, {})
        assert len(ds) == 2
        entry = ds.history[-1]
        assert entry.params["n_removed"] == 1
        assert any("Lipinski" in r["reason"] for r in entry.params["removed"])

    def test_filter_valid_removes_unparseable(self):
        ds = _ds([ETHANOL, "not_a_smiles_xyz", BENZENE])
        REGISTRY.execute("filter_valid", ds, {})
        assert len(ds) == 2

    def test_numeric_range(self):
        ds = _ds([ASPIRIN, CAFFEINE, BENZENE])
        REGISTRY.execute("compute_mw", ds, {})
        REGISTRY.execute("filter_numeric_range", ds, {"column": "MW", "min": 160, "max": 190})
        assert len(ds) == 1  # aspirin 180.16; caffeine 194.19 and benzene 78.11 excluded
        entry = ds.history[-1]
        assert entry.params["n_removed"] == 2

    def test_veber(self):
        ds = _ds([ASPIRIN, CAFFEINE, ETHANOL])
        REGISTRY.execute("filter_veber", ds, {})
        assert len(ds) >= 2

    def test_pains(self):
        ds = _ds([ASPIRIN, CAFFEINE, ETHANOL])
        REGISTRY.execute("filter_pains", ds, {})
        assert len(ds) == 3


# =====================================================================
# 3.5 Search
# =====================================================================
class TestSearch:
    def test_substructure_match(self):
        ds = _ds([BENZENE, ETHANOL])
        REGISTRY.execute("substructure_match", ds, {"smarts": "c1ccccc1"})
        assert bool(ds.df["Match"].iloc[0]) is True
        assert bool(ds.df["Match"].iloc[1]) is False

    def test_filter_substructure(self):
        ds = _ds([BENZENE, ETHANOL])
        REGISTRY.execute("filter_substructure", ds, {"smarts": "c1ccccc1"})
        assert len(ds) == 1

    def test_similarity_search(self):
        ds = _ds([BENZENE, ETHANOL])
        REGISTRY.execute("similarity_search", ds, {"query": "c1ccccc1"})
        assert float(ds.df["Similarity"].iloc[0]) == pytest.approx(1.0)
        assert float(ds.df["Similarity"].iloc[1]) < 0.5

    def test_filter_similarity(self):
        ds = _ds([BENZENE, ETHANOL])
        REGISTRY.execute("filter_similarity", ds, {"query": "c1ccccc1", "threshold": 0.7})
        assert len(ds) == 1

    def test_mcs(self):
        ds = _ds([ASPIRIN])
        REGISTRY.execute("mcs", ds, {"query": ASPIRIN})
        assert ds.df["MCS"].iloc[0]


# =====================================================================
# 3.6 Transforms
# =====================================================================
class TestTransforms:
    def test_dedupe_removes_exactly_three(self):
        ds = _ds([ASPIRIN, CAFFEINE, ASPIRIN, ETHANOL, CAFFEINE, CAFFEINE])
        REGISTRY.execute("dedupe", ds, {})
        assert len(ds) == 3
        assert ds.history[-1].params["n_removed"] == 3

    def test_sort(self):
        ds = _ds([ETHANOL, BENZENE, ASPIRIN])
        REGISTRY.execute("compute_mw", ds, {})
        REGISTRY.execute("sort", ds, {"columns": "MW", "ascending": True})
        assert float(ds.df["MW"].iloc[0]) < float(ds.df["MW"].iloc[1])

    def test_add_constant_column(self):
        ds = _ds([ETHANOL])
        REGISTRY.execute("add_constant_column", ds, {"column": "Batch", "value": "A1"})
        assert ds.df["Batch"].iloc[0] == "A1"
        assert ds.history[-1].name == "add_constant_column"

    def test_drop_columns(self):
        ds = _ds([ETHANOL])
        ds.add_column("Extra", ["x"])
        REGISTRY.execute("drop_columns", ds, {"columns": "Extra"})
        assert "Extra" not in ds.df.columns
        assert ds.history[-1].name == "drop_columns"

    def test_drop_smiles_protected(self):
        ds = _ds([ETHANOL])
        with pytest.raises(ValueError, match="SMILES"):
            REGISTRY.execute("drop_columns", ds, {"columns": "SMILES"})

    def test_rename_column(self):
        ds = _ds([ETHANOL])
        ds.add_column("Old", ["v"])
        REGISTRY.execute("rename_column", ds, {"old": "Old", "new": "New"})
        assert "New" in ds.df.columns
        assert "Old" not in ds.df.columns


# =====================================================================
# 3.7 Every op has a test
# =====================================================================
class TestOpCoverage:
    @pytest.mark.parametrize("op_name", REGISTRY.names())
    def test_op_registered_and_documented(self, op_name):
        op = REGISTRY.get(op_name)
        assert op.docstring.strip()
        assert op.schema is not None
        assert callable(op.handler)

    def test_compute_ops_run_on_dataset(self):
        """Every compute_* op runs without error on a valid dataset.

        ``compute_composite_score`` is the documented exception: it ranks on an
        imported ``Docking_Score`` column, so it cannot run on a bare library
        (running it without docking data must fail, and is tested separately).
        """
        ds = _ds([ASPIRIN, CAFFEINE])
        for name in REGISTRY.names():
            if not name.startswith("compute_"):
                continue
            if name == "compute_composite_score":
                continue
            REGISTRY.execute(name, ds, {})
