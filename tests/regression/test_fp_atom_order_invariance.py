"""P1.3 — a fingerprint is invariant to SMILES atom ordering."""

from __future__ import annotations

from rdkit import Chem

from rdkitai.engine.fp.backends import rdkit_cpu
from rdkitai.engine.fp.spec import FingerprintSpec

# The same molecule (aspirin) written with different atom orders.
EQUIVALENT_PAIRS = [
    ("CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1OC(=O)C"),
    ("CCO", "OCC"),
    ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
]


def _fp(smiles: str, spec: FingerprintSpec) -> tuple[list[int], list[int] | None]:
    mol = Chem.MolFromSmiles(smiles)
    return rdkit_cpu.fingerprint(mol, spec)


def test_fingerprint_invariant_to_atom_order():
    spec = FingerprintSpec()  # ECFP4-2048
    for a, b in EQUIVALENT_PAIRS:
        assert _fp(a, spec) == _fp(b, spec)


def test_maccs_invariant_to_atom_order():
    spec = FingerprintSpec(family="maccs", n_bits=167)
    for a, b in EQUIVALENT_PAIRS:
        assert _fp(a, spec) == _fp(b, spec)
