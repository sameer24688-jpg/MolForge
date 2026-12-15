"""Scorecard operations — the locally computable screening scores.

Each score is pinned against the published transform (Wager CNS-MPO, Gupta BBB,
Ertl SA) and against a hand-checked molecule, because a silently rescaled score
would still "look" plausible in a table.
"""

from __future__ import annotations

import pandas as pd
import pytest
from rdkit import Chem

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.scorecard import (
    BBB_SCORE_THRESHOLD,
    CNS_MPO_THRESHOLD,
    DOCKING_WEIGHTS,
    bbb_score,
    chem_class,
    cns_mpo,
    docking_weight,
    esol_logs,
    grade_penalties,
    grade_rationale,
    hump,
    mono_decreasing,
    sa_score,
    solubility_class,
)


def _dataset(smiles: list[str]) -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": smiles}), smiles_col="SMILES")


# ---------------------------------------------------------------------------
# SA score
# ---------------------------------------------------------------------------
def test_sa_score_matches_the_published_ertl_values():
    """Ertl's own worked examples: ethanol ~1.98, aspirin ~1.58."""
    assert sa_score(Chem.MolFromSmiles("CCO")) == pytest.approx(1.98, abs=0.02)
    assert sa_score(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")) == pytest.approx(
        1.58, abs=0.02
    )


def test_sa_score_is_harder_for_a_complex_natural_product():
    simple = sa_score(Chem.MolFromSmiles("CCCCCC"))
    complex_mol = sa_score(Chem.MolFromSmiles("CC1CC2C(CC1)C3(CCCC3)C2C"))
    assert simple is not None and complex_mol is not None
    assert complex_mol > simple


def test_sa_score_is_none_for_no_molecule():
    assert sa_score(None) is None


# ---------------------------------------------------------------------------
# desirability transforms
# ---------------------------------------------------------------------------
def test_mono_decreasing_is_flat_then_linear_then_zero():
    assert mono_decreasing(2.0, 3.0, 5.0) == 1.0
    assert mono_decreasing(4.0, 3.0, 5.0) == pytest.approx(0.5)
    assert mono_decreasing(6.0, 3.0, 5.0) == 0.0


def test_mono_decreasing_rejects_a_missing_value():
    assert mono_decreasing(None, 3.0, 5.0) is None
    assert mono_decreasing(float("nan"), 3.0, 5.0) is None


def test_hump_is_zero_outside_its_window():
    assert hump(10.0, 20.0, 40.0, 90.0, 120.0) == 0.0
    assert hump(130.0, 20.0, 40.0, 90.0, 120.0) == 0.0
    assert hump(60.0, 20.0, 40.0, 90.0, 120.0) == 1.0


# ---------------------------------------------------------------------------
# CNS-MPO (Wager 2010)
# ---------------------------------------------------------------------------
def test_cns_mpo_is_six_when_every_property_is_ideal():
    assert cns_mpo(clogp=2.0, clogd=1.0, mw=300.0, tpsa=60.0, hbd=0.0, pka_basic=8.0) == 6.0


def test_cns_mpo_penalises_a_large_lipophilic_basic_amine():
    score = cns_mpo(clogp=6.0, clogd=5.0, mw=600.0, tpsa=150.0, hbd=4.0, pka_basic=10.5)
    assert score == 0.0


def test_cns_mpo_treats_a_missing_basic_centre_as_desirable():
    """No basic centre means no pKa penalty — the Wager convention."""
    with_centre = cns_mpo(2.0, 1.0, 300.0, 60.0, 0.0, 10.0)
    without_centre = cns_mpo(2.0, 1.0, 300.0, 60.0, 0.0, None)
    assert with_centre is not None and without_centre is not None
    assert without_centre > with_centre


def test_cns_mpo_needs_every_input():
    assert cns_mpo(None, 1.0, 300.0, 60.0, 0.0, 8.0) is None


# ---------------------------------------------------------------------------
# BBB score (Gupta 2019)
# ---------------------------------------------------------------------------
def test_bbb_score_favours_a_small_two_ring_amine():
    score = bbb_score(2.0, 20.0, 0.2, 60.0, 9.0)
    assert score is not None
    assert score >= BBB_SCORE_THRESHOLD


def test_bbb_score_is_low_for_a_large_polar_acid():
    score = bbb_score(3.0, 45.0, 0.45, 140.0, 4.0)
    assert score is not None
    assert score < BBB_SCORE_THRESHOLD


def test_bbb_score_requires_structural_inputs():
    assert bbb_score(None, 20.0, 0.2, 60.0, 9.0) is None


# ---------------------------------------------------------------------------
# ESOL solubility
# ---------------------------------------------------------------------------
def test_esol_matches_the_delaney_equation():
    assert esol_logs(2.0, 200.0, 3.0, 1.0) == pytest.approx(
        0.16 - 0.63 * 2.0 - 0.0062 * 200.0 + 0.066 * 3.0 - 0.74 * 1.0
    )


@pytest.mark.parametrize(
    "logs,expected",
    [(-2.0, "High"), (-4.0, "High"), (-5.0, "Moderate"), (-6.0, "Moderate"),
     (-6.1, "Poor"), (None, "Poor")],
)
def test_solubility_class_boundaries(logs, expected):
    assert solubility_class(logs) == expected


# ---------------------------------------------------------------------------
# ChemClass
# ---------------------------------------------------------------------------
def _classify(smiles: str) -> tuple[str, float]:
    mol = Chem.MolFromSmiles(smiles)
    from rdkit.Chem import Descriptors, rdMolDescriptors

    label = chem_class(
        mol,
        mw=Descriptors.MolWt(mol),
        logp=Descriptors.MolLogP(mol),
        hbd=rdMolDescriptors.CalcNumHBD(mol),
        hba=rdMolDescriptors.CalcNumHBA(mol),
        tpsa=rdMolDescriptors.CalcTPSA(mol),
        fsp3=rdMolDescriptors.CalcFractionCSP3(mol),
        rings=rdMolDescriptors.CalcNumRings(mol),
        rot_bonds=rdMolDescriptors.CalcNumRotatableBonds(mol),
        stereo_centers=rdMolDescriptors.CalcNumAtomStereoCenters(mol),
        heavy_atoms=mol.GetNumHeavyAtoms(),
    )
    return (label, docking_weight(label))


def test_small_aliphatic_molecules_are_not_natural_product_like():
    """sp3-richness alone must not make ethanol an NP: that skews its weight."""
    assert _classify("CCO")[0] == "Ro5"


def test_a_macrocycle_is_natural_product_like():
    label, weight = _classify("C1CCCCCCCCCCCC(=O)N1")
    assert label == "NP_like"
    assert weight == DOCKING_WEIGHTS["NP_like"]


def test_a_large_flexible_polar_molecule_is_protac_like():
    """A real PROTAC: MW > 700, TPSA >= 120, >= 3 rings, >= 8 rotatable bonds."""
    protac = (
        "O=C(NCCOCCOCCOCCNC(=O)c1ccc(cc1)C2CCN(CC2)C(=O)Cc3ccc(cc3)C(=O)N4CCN(CC4)"
        "c5ccc(cc5)C6CCN(CC6)C(=O)C)c7ccc(cc7)C8CCN(CC8)C"
    )
    label, weight = _classify(protac)
    assert label == "PROTAC"
    assert weight == DOCKING_WEIGHTS["PROTAC"]


def test_a_macrocycle_is_never_classified_as_protac():
    """Macrocycles look large and flexible but are NP-like by convention."""
    from rdkitai.engine.scorecard import is_protac_like

    mol = Chem.MolFromSmiles("C1CCCCCCCCCCCCCCCCCCCCCCCC1")
    assert mol is not None
    assert is_protac_like(mol, mw=900.0, tpsa=200.0, ring_count=5.0, rot_bonds=12.0) is False


def test_docking_weight_falls_back_for_an_unknown_class():
    assert docking_weight("not_a_class") == 0.5


# ---------------------------------------------------------------------------
# Compound grade
# ---------------------------------------------------------------------------
def test_grade_penalties_are_the_documented_ones():
    penalties = grade_penalties(
        structural_alerts="brenk", solubility="Poor", sa_score_value=7.5
    )
    assert [points for points, _ in penalties] == [2, 1, 1]


def test_a_clean_lipinski_compliant_molecule_grades_a():
    letter, rationale = grade_rationale(
        penalties=[],
        logp=2.0,
        lipinski_pass=True,
    )
    assert letter == "A"
    assert "no penalties" in rationale


def test_a_high_logp_molecule_auto_rejects():
    letter, rationale = grade_rationale(penalties=[], logp=6.5, lipinski_pass=False)
    assert letter == "D"
    assert "logP" in rationale


def test_failing_lipinski_with_one_penalty_drops_a_to_c():
    passed, _ = grade_rationale(
        penalties=[(1, "poor aqueous solubility (ESOL)")],
        logp=2.0,
        lipinski_pass=True,
    )
    failed, _ = grade_rationale(
        penalties=[(1, "poor aqueous solubility (ESOL)")],
        logp=2.0,
        lipinski_pass=False,
    )
    assert (passed, failed) == ("B", "C")


# ---------------------------------------------------------------------------
# Ops
# ---------------------------------------------------------------------------
def test_scorecard_ops_keep_every_row_and_record_lineage():
    ds = _dataset(["CCO", "not_a_smiles", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"])
    for name, params in [
        ("compute_sa_score", {}),
        ("compute_logd", {"pH": [7.4]}),
        ("compute_cns_mpo", {"pH": 7.4}),
        ("compute_bbb_score", {}),
        ("compute_cns_profile", {}),
        ("compute_chem_class", {}),
        ("flag_structural_alerts", {}),
        ("compute_compound_grade", {}),
    ]:
        before = len(ds)
        ds = REGISTRY.execute(name, ds, params)
        assert len(ds) == before, name
        assert ds.history[-1].name == name
    for column in ("SA_Score", "CNS_MPO", "BBB_Score", "CNS_Profile", "ChemClass",
                   "Compound_Grade", "Structural_Alerts"):
        assert column in ds.columns, column
        assert column in ds.derived_columns, column


def test_unparseable_rows_score_missing_not_zero():
    ds = REGISTRY.execute("compute_sa_score", _dataset(["CCO", "not_a_smiles"]), {})
    values = ds.df["SA_Score"].tolist()
    assert values[0] is not None and values[0] == values[0]
    assert pd.isna(values[1])


def test_cns_profile_needs_both_scores_and_says_so():
    with pytest.raises(ValueError, match="compute_cns_mpo"):
        REGISTRY.execute("compute_cns_profile", _dataset(["CCO"]), {})


def test_cns_profile_is_only_positive_when_both_thresholds_pass():
    ds = _dataset(["CCO", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CCCCCCCCCCCCCCCCCCCC"])
    REGISTRY.execute("compute_cns_mpo", ds, {"pH": 7.4})
    REGISTRY.execute("compute_bbb_score", ds, {})
    ds = REGISTRY.execute("compute_cns_profile", ds, {})
    for mpo, bbb, profile in zip(
        ds.df["CNS_MPO"].tolist(),
        ds.df["BBB_Score"].tolist(),
        ds.df["CNS_Profile"].tolist(),
        strict=False,
    ):
        if mpo is None or bbb is None:
            continue
        expected = "CNS+" if (mpo >= CNS_MPO_THRESHOLD and bbb >= BBB_SCORE_THRESHOLD) else "CNS-"
        assert profile == expected


def test_flag_structural_alerts_keeps_the_row_and_names_the_rule_set():
    ds = REGISTRY.execute("flag_structural_alerts", _dataset(["O=C1C=CC(=O)C=C1", "CCO"]), {})
    assert len(ds) == 2
    quinone, ethanol = ds.df["Structural_Alerts"].tolist()
    assert "brenk" in quinone
    assert ethanol == ""
    assert ds.df["Alert_Count"].tolist()[0] >= 1


def test_flag_structural_alerts_rejects_an_unknown_rule_set():
    """The schema enum is the gate: an unknown rule set never reaches a handler."""
    from rdkitai.engine.registry import ParamValidationError

    with pytest.raises(ParamValidationError, match="rule_sets"):
        REGISTRY.execute(
            "flag_structural_alerts", _dataset(["CCO"]), {"rule_sets": ["nope"]}
        )


def test_grade_uses_the_alerts_column_when_it_exists():
    ds = _dataset(["CCO"])
    REGISTRY.execute("flag_structural_alerts", ds, {})
    ds = REGISTRY.execute("compute_compound_grade", ds, {})
    assert ds.history[-1].params["used_alert_column"] is True
    assert ds.history[-1].params["used_sa_column"] is False


def test_grade_recomputes_sa_when_the_column_is_absent():
    ds = REGISTRY.execute("compute_compound_grade", _dataset(["CCO"]), {})
    assert ds.history[-1].params["used_sa_column"] is False
    assert ds.df["Compound_Grade"].tolist() == ["A — Optimal"]
