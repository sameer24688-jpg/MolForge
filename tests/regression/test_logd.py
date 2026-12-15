"""P1.8 — CrippenLogP consolidation and logD(pH).

The closed-form analytic values are the ground truth for the exit test. Note:
pyridine is ~99% neutral at pH 7.4, so its logD is ≈ +1.08 (logP), not the
−1.55 that appears in the plan's salt-table-style example; the plan's acetic
acid (−2.55) and benzene (logD == logP) figures are correct.
"""

from __future__ import annotations

import math
from itertools import pairwise

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.logd import compute_logd, ionizable_sites, logp_neutral


def _ds(smiles: list[str]) -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": smiles}), smiles_col="SMILES")


def _logp(smiles: str) -> float:
    return float(Descriptors.MolLogP(Chem.MolFromSmiles(smiles)))


def test_crippen_logp_registered_and_equals_logp():
    ds = _ds(["CC(=O)O"])
    REGISTRY.execute("compute_logp", ds, {})
    REGISTRY.execute("compute_crippen_logp", ds, {})
    assert ds.df["LogP"].iloc[0] == ds.df["CrippenLogP"].iloc[0]


def test_slogp_is_deprecated_alias():
    from rdkitai.engine.registry import REGISTRY as R

    doc = R.get("compute_slogp").docstring
    assert "deprecated" in doc.lower() or "alias" in doc.lower()


def test_acetic_acid_analytic_logd():
    # pKa 4.76, logP 0.09 -> logD7.4 = -2.55 (closed form).
    ds = pd.DataFrame({"SMILES": ["CC(=O)O"], "pKa": [4.76]})
    dataset = Dataset(ds, smiles_col="SMILES")
    REGISTRY.execute("compute_logd", dataset, {"pka_source": "column", "pka_column": "pKa"})
    assert abs(float(dataset.df["LogD_pH7.4"].iloc[0]) - (-2.55)) < 0.01


def test_pyridine_logd_neutral_at_7_4():
    # Corrected: pyridine is a base (pKa 5.2) and ~99% neutral at pH 7.4.
    ds = _ds(["c1ccncc1"])
    REGISTRY.execute("compute_logd", ds, {})
    logd = float(ds.df["LogD_pH7.4"].iloc[0])
    assert abs(logd - _logp("c1ccncc1")) < 0.05


def test_benzene_logd_equals_logp():
    ds = _ds(["c1ccccc1"])
    REGISTRY.execute("compute_logd", ds, {"pH": [1.0, 7.4, 14.0]})
    logp = _logp("c1ccccc1")
    for col in ("LogD_pH1", "LogD_pH7.4", "LogD_pH14"):
        assert abs(float(ds.df[col].iloc[0]) - logp) < 1e-9


def test_glycine_uses_both_sites():
    sites = ionizable_sites(Chem.MolFromSmiles("NCC(=O)O"))
    kinds = {kind for kind, _ in sites}
    assert "acid" in kinds and "base" in kinds
    ds = _ds(["NCC(=O)O"])
    REGISTRY.execute("compute_logd", ds, {})
    assert ds.df["LogD_pH7.4"].iloc[0] is not pd.NA


def test_acid_decreases_and_base_increases_monotonically():
    ds = _ds(["CC(=O)O", "c1ccncc1"])
    REGISTRY.execute("compute_logd", ds, {"pH": [1.0, 4.0, 7.4, 10.0, 14.0]})
    acid = [float(ds.df[f"LogD_pH{p:g}"].iloc[0]) for p in (1.0, 4.0, 7.4, 10.0, 14.0)]
    base = [float(ds.df[f"LogD_pH{p:g}"].iloc[1]) for p in (1.0, 4.0, 7.4, 10.0, 14.0)]
    assert all(a >= b for a, b in pairwise(acid))  # acid: logD non-increasing
    assert all(a <= b for a, b in pairwise(base))  # base: logD non-decreasing


def test_permanent_charge_flagged():
    ds = _ds(["C[N+](C)(C)C"])
    REGISTRY.execute("compute_logd", ds, {})
    assert ds.df["LogD_pH7.4"].iloc[0] is pd.NA
    assert ds.df["_rdkitai_flag"].iloc[0] == "permanent_charge"


def test_nitro_is_not_permanent_charge():
    """Regression: nitro N+ is dipolar/neutral, not a permanent cation."""
    smi = "O=[N+]([O-])c1ccccc1"
    value, flag = compute_logd(Chem.MolFromSmiles(smi), 7.4)
    assert flag == ""
    assert value is not None
    assert abs(value - _logp(smi)) < 1e-9  # no ionizable site -> logP exactly


def test_aromatic_ammonium_is_permanent():
    """Regression: N-methylpyridinium is a true permanent cation."""
    ds = _ds(["c1cc[n+](C)cc1"])
    REGISTRY.execute("compute_logd", ds, {})
    assert ds.df["LogD_pH7.4"].iloc[0] is pd.NA
    assert ds.df["_rdkitai_flag"].iloc[0] == "permanent_charge"


def test_sulfonium_is_permanent():
    ds = _ds(["C[S+](C)C"])
    REGISTRY.execute("compute_logd", ds, {})
    assert ds.df["LogD_pH7.4"].iloc[0] is pd.NA
    assert ds.df["_rdkitai_flag"].iloc[0] == "permanent_charge"


def test_zwitterion_dominant_flagged():
    """Ampholyte at pH between its pKa values is low-confidence, not clean."""
    value, flag = compute_logd(Chem.MolFromSmiles("NCC(=O)O"), 7.4)
    assert value is not None
    assert flag == "zwitterion_dominant"


def test_missing_pka_flagged():
    value, flag = compute_logd(Chem.MolFromSmiles("CC(=O)O"), 7.4, pka_value=float("nan"))
    assert value is None
    assert flag == "missing_pka"


def test_too_many_sites_flagged():
    ds = _ds(["NCC(=O)O"])  # glycine has 2 ionizable sites
    REGISTRY.execute("compute_logd", ds, {"max_ionizable_sites": 1})
    assert ds.df["LogD_pH7.4"].iloc[0] is pd.NA
    assert ds.df["_rdkitai_flag"].iloc[0] == "too_many_sites"


def test_logd_at_pka_is_logp_minus_0_301():
    # Unit check: at pH == pKa, the closed form gives logP - log10(2).
    value = compute_logd(
        Chem.MolFromSmiles("CC(=O)O"), 4.5, pka_value=4.5
    )[0]
    assert abs(value - (_logp("CC(=O)O") - math.log10(2))) < 1e-6


def test_tertiary_aliphatic_amine_is_ionizable():
    """Regression: the N-H based rule missed every tertiary amine.

    Amitriptyline, haloperidol and imipramine are all tertiary-amine drugs, so
    treating them as neutral made logD7.4 equal logP, 1-2 log units too high.
    """
    for smiles in (
        "CN(C)CC=C1c2ccccc2CCc2ccccc21",  # amitriptyline
        "OC1(CCN(CC1)CCC(=O)c1ccc(F)cc1)c1ccc(Cl)cc1",  # haloperidol
        "CCN(CC)CC",  # triethylamine
    ):
        mol = Chem.MolFromSmiles(smiles)
        assert ionizable_sites(mol), smiles
        logd = compute_logd(mol, 7.4)[0]
        assert logd is not None
        assert logd < logp_neutral(mol) - 1.0, smiles


def test_tertiary_amide_and_urea_are_not_basic_amines():
    for smiles in ("CN(C)C=O", "CN(C)C(N)=O", "CN1C(=O)CCC1"):
        assert ionizable_sites(Chem.MolFromSmiles(smiles)) == [], smiles


def test_n_oxide_and_nitro_are_not_tertiary_amines():
    for smiles in ("C[N+](C)(C)[O-]", "O=[N+]([O-])c1ccccc1"):
        assert ionizable_sites(Chem.MolFromSmiles(smiles)) == [], smiles


def test_purine_dione_imine_is_weakly_basic():
    """Caffeine's imidazole N is deactivated by the fused dione (pKa ~1).

    Scoring it at the isolated-imidazole 7.0 ionised caffeine at pH 7.4 and
    put logD7.4 at -1.17 when caffeine is essentially neutral there.
    """
    for smiles in (
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine
        "Cn1c(=O)c2[nH]cnc2n(C)c1=O",  # theophylline
    ):
        mol = Chem.MolFromSmiles(smiles)
        assert ionizable_sites(mol) == [("base", 1.0)]
        logd = compute_logd(mol, 7.4)[0]
        assert abs(logd - _logp(smiles)) < 0.05
    # A plain imidazole keeps the normal pKa.
    assert ionizable_sites(Chem.MolFromSmiles("c1c[nH]cn1")) == [("base", 7.0)]


def test_hydroxycoumarin_is_acidic():
    """Warfarin's 4-hydroxycoumarin enol was invisible, so logD equalled logP."""
    warfarin = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"
    mol = Chem.MolFromSmiles(warfarin)
    sites = ionizable_sites(mol)
    assert sites == [("acid", 4.8)]
    logd = compute_logd(mol, 7.4)[0]
    assert logd is not None
    assert logd < _logp(warfarin) - 2.0
    assert 0.5 <= logd <= 1.5  # literature logD7.4 ~ 1.0
    # A coumarin without the enol stays neutral.
    assert ionizable_sites(Chem.MolFromSmiles("O=c1ccc2ccccc2o1")) == []


def test_biguanide_is_one_site():
    """Metformin previously had no basic site at all (logD == logP).

    Its two amidine centres share a nitrogen, so they must collapse to one
    pKa rather than being counted twice.
    """
    metformin = "CN(C)C(=N)NC(=N)N"
    assert ionizable_sites(Chem.MolFromSmiles(metformin)) == [("base", 12.4)]
    logd = compute_logd(Chem.MolFromSmiles(metformin), 7.4)[0]
    assert logd is not None and logd < _logp(metformin) - 4.0


def test_amidine_and_guanidine_outrank_the_amine_rules():
    """A benzamidine N must not be scored as a plain aliphatic amine."""
    assert ionizable_sites(Chem.MolFromSmiles("NC(=N)c1ccccc1")) == [("base", 12.5)]
    assert ionizable_sites(Chem.MolFromSmiles("NC(=N)N")) == [("base", 13.6)]
    arginine = Chem.MolFromSmiles("N[C@@H](CCCNC(=N)N)C(=O)O")
    assert ("base", 13.6) in ionizable_sites(arginine)
    assert ("base", 9.8) in ionizable_sites(arginine)  # alpha-amine
    assert len(ionizable_sites(arginine)) == 3  # acid + guanidine + alpha-amine
