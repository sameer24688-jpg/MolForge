"""Docking support — score import, readiness, and the composite ranking.

MolForge does not dock, so these tests pin the part it *does* own: reading a
docking engine's output correctly, refusing to guess a match, and never
attaching one ligand's pose to another ligand's row.
"""

from __future__ import annotations

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.docking import (
    DockingParseError,
    match_id_column,
    merge_scores,
    parse_docking_file,
)

_VINA = """MODEL 1
REMARK VINA RESULT:    -7.9      0.000      0.000
REMARK  Name = lig_A
ATOM      1  C   UNL     1       0.000   0.000   0.000  1.00  0.00     0.000 C
ENDMDL
MODEL 2
REMARK VINA RESULT:    -9.2      0.100      0.200
REMARK  Name = lig_B
ATOM      1  C   UNL     1       0.000   0.000   0.000  1.00  0.00     0.000 C
ENDMDL
"""

_GLIDE = "title,r_i_docking_score,r_i_glide_gscore\nlig_A,-7.1,-7.0\nlig_B,-8.4,-8.3\n"


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def test_parse_vina_pdbqt_reads_every_model(tmp_path):
    path = tmp_path / "out.pdbqt"
    path.write_text(_VINA, encoding="utf-8")
    parsed = parse_docking_file(path)
    assert parsed.engine == "vina"
    assert parsed.frame["Docking_ID"].tolist() == ["lig_A", "lig_B"]
    assert parsed.frame["Docking_Score"].tolist() == [-7.9, -9.2]


def test_parse_vina_pdbqt_falls_back_to_the_model_number(tmp_path):
    path = tmp_path / "out.pdbqt"
    path.write_text(
        "MODEL 1\nREMARK VINA RESULT: -6.5 0.0 0.0\nENDMDL\n", encoding="utf-8"
    )
    parsed = parse_docking_file(path)
    assert parsed.frame["Docking_ID"].tolist() == ["model:1"]


def test_parse_vina_pdbqt_records_models_without_a_score(tmp_path):
    path = tmp_path / "out.pdbqt"
    path.write_text(
        "MODEL 1\nREMARK VINA RESULT: -6.5 0.0 0.0\nENDMDL\n"
        "MODEL 2\nATOM 1 C UNL 1 0 0 0\nENDMDL\n",
        encoding="utf-8",
    )
    parsed = parse_docking_file(path)
    assert len(parsed) == 1
    assert parsed.skipped == ["model:2"]


def test_parse_glide_csv_detects_the_engine_from_the_columns(tmp_path):
    path = tmp_path / "glide_export.csv"
    path.write_text(_GLIDE, encoding="utf-8")
    parsed = parse_docking_file(path)
    assert parsed.engine == "glide"
    assert parsed.frame["Docking_Score"].tolist() == [-7.1, -8.4]


def test_parse_table_skips_a_non_numeric_score_instead_of_coercing_it(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text("Name,Score\na,-1.0\nb,N/A\nc,-3.0\n", encoding="utf-8")
    parsed = parse_docking_file(path)
    assert parsed.frame["Docking_ID"].tolist() == ["a", "c"]
    assert parsed.skipped == ["b"]


def test_parse_without_an_id_or_score_column_fails_loudly(tmp_path):
    path = tmp_path / "weird.csv"
    path.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(DockingParseError, match="identifier column"):
        parse_docking_file(path)


def test_parse_of_a_non_table_non_pdbqt_file_fails_loudly(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("just some prose\n", encoding="utf-8")
    with pytest.raises(DockingParseError):
        parse_docking_file(path)


def test_parse_of_an_empty_file_fails_loudly(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(DockingParseError, match="empty"):
        parse_docking_file(path)


def test_parse_of_a_missing_file_is_a_docking_error_not_a_crash(tmp_path):
    path = tmp_path / "no_such_scores.csv"
    with pytest.raises(DockingParseError, match="cannot read"):
        parse_docking_file(path)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def test_match_prefers_a_named_column_then_the_known_candidates():
    assert match_id_column(["SMILES", "Name", "ID"], None) == "Name"
    assert match_id_column(["SMILES", "CompoundID"], None) == "CompoundID"
    assert match_id_column(["SMILES", "Batch"], "Batch") == "Batch"


def test_match_refuses_to_guess_when_no_id_column_exists():
    with pytest.raises(DockingParseError, match="no identifier column"):
        match_id_column(["SMILES", "MW"], None)


def test_match_rejects_a_column_the_dataset_does_not_have():
    with pytest.raises(DockingParseError, match="not in the dataset"):
        match_id_column(["SMILES"], "Name")


def test_merge_reports_both_sides_of_a_partial_match():
    scores = pd.DataFrame(
        {
            "Docking_ID": ["A", "b", "ghost"],
            "Docking_Score": [-1.0, -2.0, -3.0],
            "Docking_Engine": ["vina"] * 3,
        }
    )
    values, report = merge_scores(["a", "B", "missing"], scores)
    assert values == [-1.0, -2.0, None]
    assert report.matched == 2
    assert report.unmatched_rows == ["missing"]
    assert report.unused_scores == ["ghost"]


def test_merge_ignores_a_duplicated_ligand_id_rather_than_picking_one():
    scores = pd.DataFrame(
        {
            "Docking_ID": ["A", "A"],
            "Docking_Score": [-1.0, -9.0],
            "Docking_Engine": ["vina", "vina"],
        }
    )
    values, report = merge_scores(["A"], scores)
    assert values == [None]
    assert report.matched == 0


# ---------------------------------------------------------------------------
# import_docking_scores op
# ---------------------------------------------------------------------------
def _named_dataset() -> Dataset:
    return Dataset(
        pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CCN"], "Name": ["A", "B", "C"]}),
        smiles_col="SMILES",
    )


def test_import_op_joins_scores_and_reports_the_gaps(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text("Name,Score\nA,-1.0\nb,-2.0\nzzz,-3.0\n", encoding="utf-8")
    ds = REGISTRY.execute("import_docking_scores", _named_dataset(), {"path": str(path)})
    assert ds.df["Docking_Score"].tolist()[:2] == [-1.0, -2.0]
    assert pd.isna(ds.df["Docking_Score"].tolist()[2])
    detail = ds.history[-1].params
    assert detail["matched"] == 2
    assert detail["n_unmatched"] == 1
    assert detail["unused_scores"] == ["zzz"]


def test_import_op_requires_a_path():
    with pytest.raises(ValueError, match="needs a 'path'"):
        REGISTRY.execute("import_docking_scores", _named_dataset(), {})


def test_import_path_may_never_come_from_a_plan():
    """The privacy contract: a plan can talk about docking, never about files."""
    from rdkitai.ai.safety import PlanValidationError, validate_plan

    plan = {
        "steps": [
            {"op": "import_docking_scores", "params": {"path": "C:/secrets/vina.csv"}}
        ]
    }
    with pytest.raises(PlanValidationError, match="UI-only input|looks like a file path"):
        validate_plan(plan, user_text="import docking scores")


# ---------------------------------------------------------------------------
# assess_docking_readiness
# ---------------------------------------------------------------------------
def test_readiness_flags_salts_stereo_and_tiny_fragments():
    ds = Dataset(
        pd.DataFrame(
            {
                "SMILES": [
                    "CCO",  # ready
                    "CC(=O)[O-].[Na+]",  # mixture
                    "CC(N)C(=O)O",  # undefined stereo
                    "[Cl-]",  # too small
                    "not_a_smiles",  # unparseable
                ]
            }
        ),
        smiles_col="SMILES",
    )
    ds = REGISTRY.execute("assess_docking_readiness", ds, {})
    ready = ds.df["Docking_Ready"].tolist()
    notes = ds.df["Docking_Notes"].tolist()
    assert ready == [True, False, False, False, False]
    assert "strip salts" in notes[1]
    assert "undefined stereocentre" in notes[2]
    assert "heavy atom" in notes[3]
    assert notes[4] == "unparseable SMILES"


def test_readiness_embedding_produces_one_conformer():
    ds = REGISTRY.execute(
        "assess_docking_readiness",
        Dataset(pd.DataFrame({"SMILES": ["CCO"]}), smiles_col="SMILES"),
        {"embed": True, "seed": 7},
    )
    assert ds.df["Docking_Ready"].tolist() == [True]
    assert ds.df["NumConformers"].tolist() == [1]


# ---------------------------------------------------------------------------
# compute_composite_score
# ---------------------------------------------------------------------------
def test_composite_needs_docking_scores():
    with pytest.raises(ValueError, match="Docking_Score"):
        REGISTRY.execute("compute_composite_score", _named_dataset(), {})


def test_composite_blends_with_the_class_weight_and_ranks_the_best_first():
    ds = Dataset(
        pd.DataFrame(
            {
                "SMILES": ["CCO", "c1ccccc1", "CCN"],
                "Docking_Score": [-9.0, -7.0, -5.0],
                "DockingWeight": [1.0, 1.0, 1.0],
                "QED": [0.4, 0.6, 0.5],
            }
        ),
        smiles_col="SMILES",
    )
    ds = REGISTRY.execute("compute_composite_score", ds, {})
    # weight 1.0 means the docking score alone decides the ranking
    assert ds.df["Docking_Rank"].tolist() == [1, 2, 3]
    assert ds.df["Docking_Rank_Percentile"].tolist() == [0.0, 50.0, 100.0]
    assert ds.df["Composite_Score"].tolist() == [1.0, 0.5, 0.0]


def test_composite_flags_a_hidden_gem_and_a_grade_dock_conflict():
    ds = Dataset(
        pd.DataFrame(
            {
                "SMILES": ["CCO", "CCN", "CCC", "CCCC"],
                "Docking_Score": [-9.0, -8.0, -7.0, -6.0],
            }
        ),
        smiles_col="SMILES",
    )
    ds.add_column(
        "Compound_Grade",
        ["D — Reject", "C — Borderline", "B — Acceptable", "A — Optimal"],
    )
    ds.add_column("DockingWeight", [0.5] * 4)
    ds = REGISTRY.execute("compute_composite_score", ds, {})
    flags = ds.df["GradeDockFlag"].tolist()
    assert flags[0] == "hidden_gem"
    assert flags[3] == "grade_dock_conflict"
    assert ds.history[-1].params["n_hidden_gem"] == 1
    assert ds.history[-1].params["n_conflict"] == 1


def test_composite_leaves_unscored_rows_unscored():
    ds = Dataset(
        pd.DataFrame({"SMILES": ["CCO", "CCN"], "QED": [0.5, 0.5]}),
        smiles_col="SMILES",
    )
    ds.add_column("Docking_Score", [pd.NA, -5.0])
    ds = REGISTRY.execute("compute_composite_score", ds, {})
    assert pd.isna(ds.df["Composite_Score"].tolist()[0])
    assert ds.df["Docking_Rank"].tolist()[1] == 1
