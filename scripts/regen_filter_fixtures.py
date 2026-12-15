"""Regenerate tests/fixtures/filters/<rule>.smi with diverse, verified fixtures.

Convention (locked by tests/regression/test_filters.py): the first 20 lines of
each file are POSITIVES for that rule set (must be removed by the filter) and
the last 20 lines are NEGATIVES (must be kept).

Positives are drawn from a curated pool of reactive chemotypes tagged with a
semantic class, so a rule set can never pass on a single homogeneous
chemotype again. Negatives come from a drug-like pool verified to match no
rule set. The script fails loudly if any rule set cannot reach 20 distinct
positives, 20 clean negatives, or >= 4 distinct chemotype classes.

Run:  python scripts/regen_filter_fixtures.py
"""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem

from rdkitai.engine.filters import ALL_RULE_SETS, SMARTS_RULE_SETS, alerts

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "tests" / "fixtures" / "filters"

# (chemotype class, SMILES). One class per semantic family so the diversity
# assertion in this script / in test_filters.py has something to measure.
POSITIVES: list[tuple[str, str]] = [
    ("nitro", "O=[N+]([O-])c1ccccc1"),
    ("nitro", "O=[N+]([O-])c1ccc(Cl)cc1"),
    ("nitro", "O=[N+]([O-])c1ccc(C)cc1"),
    ("nitro", "CC[N+](=O)[O-]"),
    ("nitro", "O=[N+]([O-])CCO"),
    ("n-oxide", "O=Nc1ccccc1"),
    ("n-oxide", "CN(C)N=O"),
    ("n-oxide", "CCN=O"),
    ("n-oxide", "CN=O"),
    ("diazo", "C=[N+]=[N-]"),
    ("diazo", "CCOC(=O)C=[N+]=[N-]"),
    ("diazo", "c1ccccc1CN=[N+]=[N-]"),
    ("diazo", "CCCN=[N+]=[N-]"),
    ("sulfonyl-halide", "CS(=O)(=O)Cl"),
    ("sulfonyl-halide", "Cc1ccc(S(=O)(=O)Cl)cc1"),
    ("sulfonyl-halide", "CCS(=O)(=O)Br"),
    ("sulfonate", "[O-]S(=O)(=O)c1ccccc1"),
    ("sulfonate", "CS(=O)(=O)[O-]"),
    ("sulfonate", "CCCOS(=O)(=O)[O-]"),
    ("acyl-halide", "CC(=O)Cl"),
    ("acyl-halide", "O=C(Cl)c1ccccc1"),
    ("acyl-halide", "CCC(=O)Br"),
    ("acyl-halide", "CC(C)C(=O)Cl"),
    ("enone", "CC(=O)C=C"),
    ("enone", "C=CC(=O)c1ccccc1"),
    ("enone", "O=C1CC=CCC1"),
    ("enone", "O=C(C=Cc1ccccc1)c2ccccc2"),
    ("enone", "CC(=O)C=C(C)C"),
    ("enamine", "C=CN"),
    ("enamine", "C=CN(C)C"),
    ("enamine", "CC=C(N)C"),
    ("enamine", "CC=CNCCO"),
    ("vinyl-sulfide", "C=CS"),
    ("vinyl-sulfide", "C=CSCC"),
    ("vinyl-sulfide", "C=CSc1ccccc1"),
    ("imine", "C=NCC"),
    ("imine", "CC=NCC"),
    ("imine", "C1CCN=CC1"),
    ("imine", "CC=Nc1ccccc1"),
    ("isocyanate", "O=C=NCC"),
    ("isocyanate", "O=C=NC1CCCCC1"),
    ("isocyanate", "O=C=NCCc1ccccc1"),
    ("isothiocyanate", "S=C=NCC"),
    ("isothiocyanate", "S=C=Nc1ccccc1"),
    ("isothiocyanate", "S=C=NCCc1ccccc1"),
    ("aldehyde", "CCC=O"),
    ("aldehyde", "O=Cc1ccccc1"),
    ("aldehyde", "CC(C)C=O"),
    ("aldehyde", "O=CCCCCC=O"),
    ("epoxide", "C1OC1"),
    ("epoxide", "C1OC1c1ccccc1"),
    ("epoxide", "CC1CO1"),
    ("epoxide", "CCOCC1CO1"),
    ("peroxide", "CCOOC"),
    ("peroxide", "CC(C)(C)OOC(C)(C)C"),
    ("peroxide", "CC(=O)OOC(C)=O"),
    ("peroxide", "O=C(OOc1ccccc1)c2ccccc2"),
    ("n-o", "NO"),
    ("n-o", "CC(C)(C)NO"),
    ("n-o", "ON=Cc1ccccc1"),
    ("n-o", "CC(=O)NO"),
    ("thiol", "CCS"),
    ("thiol", "CC(C)S"),
    ("thiol", "Sc1ccccc1"),
    ("thiol", "SCCO"),
    ("disulfide", "CSSC"),
    ("disulfide", "CCSSCC"),
    ("disulfide", "c1ccccc1SSc1ccccc1"),
    ("diketone", "CC(=O)C(=O)C"),
    ("diketone", "CC(=O)C=O"),
    ("diketone", "CCOC(=O)C(=O)c1ccccc1"),
    ("carbodiimide", "CN=C=NCC"),
    ("carbodiimide", "C1CCCCC1N=C=NC1CCCCC1"),
    ("carbodiimide", "CCN=C=NCC=C"),
    ("anhydride", "CC(=O)OC(C)=O"),
    ("anhydride", "O=C1CCC(=O)O1"),
    ("anhydride", "O=C1C=CC(=O)O1"),
    ("tri-anhydride", "CCOC(=O)OC(=O)OCC"),
    ("tri-anhydride", "O=C(OCc1ccccc1)OC(=O)OCc1ccccc1"),
    ("aziridine", "N1CC1"),
    ("aziridine", "CCN1CC1"),
]

#: Drug-like / benign molecules; any that match a rule set are excluded, so
#: the 20 negatives are guaranteed clean against the implementation.
CLEAN: list[str] = [
    "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "CCO", "CCCC", "C1CCCCC1",
    "CCCCCC", "Oc1ccccc1", "COc1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",          # aspirin
    "CC(=O)Nc1ccc(O)cc1",             # paracetamol
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",     # ibuprofen
    "COc1ccc2cc(ccc2c1)C(C)C(=O)O",  # naproxen
    "O=C(CCc1ccccc1)c1ccccc1",        # 1,3-diphenylpropan-1-one (non-enone)
    "O=C(c1ccccc1)c1ccccc1",          # benzophenone
    "CC(=O)Nc1ccccc1C(=O)O",          # N-acetylanthranilic acid
    "CN1CCC(CC1)N(C)C",               # benign amine
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",     # caffeine
    "OCC1OC(O)C(O)C(O)C1O",           # glucose
    "OCC(O)CO",                        # glycerol
    "OCC(O)C",                         # propylene glycol
    "O1CCOCC1",                        # dioxane
    "C1COCCN1",                        # morpholine
    "C1CCNCC1",                        # piperidine
    "c1ccncc1",                        # pyridine
    "c1cc[nH]c1",                      # pyrrole
    "c1cnccn1",                        # pyrimidine
    "CC(=O)Nc1ccccc1",                 # acetanilide
    "CC(=O)OCC",                       # ethyl acetate
    "COC(=O)c1ccccc1",                 # methyl benzoate
    "O=C(N)c1ccccc1",                  # benzamide
    "NCCO",                            # ethanolamine
    "CC(C)NCC(C)O",                    # isopropanolamine
    "CC(=O)NCCCc1ccccc1",              # benign amide
    "Cc1ccc(cc1)C(C)C(=O)O",           # ibuprofen-like
    "CC(C)(C)c1ccc(cc1)O",             # para-tert-butylphenol
    "CCOC(=O)C1=CC=CC=C1",             # ethyl benzoate
    "CCN(CC)CCO",                      # benign amino alcohol
    "O=C1NCCN1",                       # cyclic urea
    "CCC(C)C(=O)O",                    # 2-methylbutanoic acid
    "CCCCCC(=O)NCC",                   # N-ethylhexanamide
]


def _valid(smiles: str) -> bool:
    return Chem.MolFromSmiles(smiles) is not None


def _hits(family: str, smi: str) -> bool:
    mol = Chem.MolFromSmiles(smi)
    return mol is not None and bool(alerts(family, mol))


def _maximal_diverse_select(rows: list[tuple[str, str]]) -> list[str]:
    """Round-robin pick across chemotype classes for diversity."""
    by_class: dict[str, list[str]] = {}
    for cls, smi in rows:
        by_class.setdefault(cls, [])
        if smi not in by_class[cls]:
            by_class[cls].append(smi)
    by_class = dict(sorted(by_class.items()))
    picked: list[str] = []
    while len(picked) < 20 and by_class:
        for cls in list(by_class):
            if by_class[cls] and len(picked) < 20:
                picked.append(by_class[cls].pop(0))
            if not by_class[cls]:
                del by_class[cls]
    return picked


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for family in SMARTS_RULE_SETS:
        rows = [(cls, smi) for cls, smi in POSITIVES if _valid(smi) and _hits(family, smi)]
        picked = _maximal_diverse_select(rows)
        classes = [cl for cl, smi in POSITIVES if smi in picked]
        assert len(picked) >= 20, f"{family}: only {len(picked)} distinct positives"
        assert len(set(classes)) >= 4, f"{family}: too few chemotype classes ({len(set(classes))})"
        positives = picked[:20]
        assert len(set(positives)) == 20

        negatives = [s for s in CLEAN if _valid(s) and not any(_hits(f, s) for f in ALL_RULE_SETS)]
        assert len(negatives) >= 20, f"{family}: only {len(negatives)} clean negatives"
        negatives = negatives[:20]
        assert not any(_hits(family, s) for s in negatives)

        text = "\n".join(positives + negatives) + "\n"
        (OUT_DIR / f"{family}.smi").write_text(text, encoding="utf-8")
        print(f"  {family:12s} positives={len(positives)} classes={len(set(classes))} "
              f"negatives={len(negatives)}")

    print("done")


if __name__ == "__main__":
    main()

