"""P8.4 - golden regression suite.

Pinned chemistry for 20 reference molecules: descriptor values, logD(pH),
fingerprint bit hashes for every core spec, the salt table, R-group output and
preset expansion. Any change to chemistry output fails here until the baseline
is deliberately regenerated:

    RDKITAI_UPDATE_BASELINE=1 python -m pytest tests/regression/test_golden.py

Floats are pinned to 6 decimal places so the suite stays green across platforms
while still catching any real chemistry change.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY, presets
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.fp.backends import rdkit_cpu
from rdkitai.engine.fp.spec import PRESETS, FingerprintSpec

BASELINE_PATH = os.path.join(os.path.dirname(__file__), "baseline.json")
UPDATE = os.environ.get("RDKITAI_UPDATE_BASELINE") == "1"

# 20 reference molecules: neutral, acid, base, zwitterion, salt, mixture,
# permanent charge, isotope, defined stereo, fused and hetero aromatics.
REFERENCE_MOLECULES = [
    "CCO",
    "CC(=O)O",
    "c1ccncc1",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "c1ccc2[nH]ccc2c1",
    "OC(=O)c1ccccc1O",
    "CC(=O)Nc1ccc(O)cc1",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "C[N+](C)(C)CCO",
    "[Na+].[O-]c1ccccc1",
    "CC[N+](C)(C)C.Cc1ccc(cc1)S(=O)(=O)[O-]",
    "O=S(=O)(N)c1ccccc1",
    "c1ccc(cc1)-c1ccccc1",
    "C1CCCCC1",
    "FC(F)(F)c1ccc(cc1)C(=O)O",
    "[13CH3]C(=O)O",
    "C/C=C/C(=O)O",
    "c1ccc2c(c1)cccc2",
    "O=C([O-])[O-].[Na+].[Na+]",
]

_DESCRIPTOR_OPS = [
    "compute_mw",
    "compute_logp",
    "compute_tpsa",
    "compute_hbd",
    "compute_hba",
    "compute_rotatablebonds",
    "compute_heavyatoms",
    "compute_qed",
    "compute_fsp3",
    "compute_ringcount",
    "compute_aromaticrings",
    "compute_formula",
    "compute_murckoscaffold",
]

_STRING_COLUMNS = {"Formula", "MurckoScaffold", "CanonicalSMILES", "InChIKey"}

_SALT_TABLE = [
    ("[Na+].[O-]c1ccccc1", "Oc1ccccc1", ""),
    ("CC[N+](C)(C)C.Cc1ccc(cc1)S(=O)(=O)[O-]", "CC[N+](C)(C)C", ""),
    ("CCO.Cl", "CCO", ""),
    ("CC(=O)[O-].[Na+]", "CC(=O)O", ""),
    ("[Cl-].C[NH3+]", "CN", ""),
    ("CC(=O)O.NCCO", "NCCO", "mixture:2"),
    ("CCO.c1ccccc1", "c1ccccc1", "mixture:2"),
    ("[Mg+2].[Cl-].[Cl-]", "[Mg+2].[Cl-].[Cl-]", "inorganic_only"),
    ("O=S(=O)([O-])c1ccccc1.[K+]", "O=S(=O)(O)c1ccccc1", ""),
    ("CC(=O)[O-].[NH4+]", "CC(=O)O", ""),
    ("c1ccccc1.O", "c1ccccc1", ""),
    ("[K+].[Cl-]", "[K+].[Cl-]", "inorganic_only"),
]

_RGROUP_CORE = "c1ccccc1"
_RGROUP_INPUT = ["Cc1ccccc1", "Clc1ccccc1", "Oc1ccccc1", "Nc1ccccc1", "CCO"]

_LOGD_PH = [7.4, 5.0]

_cache: dict[str, Any] | None = None


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    return value


def _number(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value)
    if text in ("", "<NA>", "nan", "None"):
        return None
    return round(float(text), 6)


def _descriptor_rows() -> list[dict[str, Any]]:
    ds = Dataset(pd.DataFrame({"SMILES": list(REFERENCE_MOLECULES)}), smiles_col="SMILES")
    for op in _DESCRIPTOR_OPS:
        REGISTRY.execute(op, ds, {})
    frame = ds.df
    rows: list[dict[str, Any]] = []
    for index, smiles in enumerate(REFERENCE_MOLECULES):
        row: dict[str, Any] = {"input": smiles}
        for column in frame.columns:
            if column == "SMILES":
                continue
            value = frame[column].iloc[index]
            if column.startswith("_"):
                continue
            if column in _STRING_COLUMNS:
                row[column] = None if value is None else str(value)
            else:
                row[column] = _number(value)
        rows.append(row)
    return rows


def _logd_rows() -> list[dict[str, Any]]:
    ds = Dataset(pd.DataFrame({"SMILES": list(REFERENCE_MOLECULES)}), smiles_col="SMILES")
    REGISTRY.execute("compute_logd", ds, {"pH": list(_LOGD_PH)})
    frame = ds.df
    rows: list[dict[str, Any]] = []
    for index, smiles in enumerate(REFERENCE_MOLECULES):
        row: dict[str, Any] = {"input": smiles}
        for ph in _LOGD_PH:
            row[f"LogD_pH{ph:g}"] = _number(frame[f"LogD_pH{ph:g}"].iloc[index])
        row["flag"] = str(frame["_rdkitai_flag"].iloc[index] or "")
        rows.append(row)
    return rows


def _fingerprint_rows() -> dict[str, Any]:
    sections: dict[str, Any] = {}
    for name in sorted(PRESETS):
        spec = FingerprintSpec.from_preset(name)
        digests = []
        for smiles in REFERENCE_MOLECULES:
            mol = Dataset(pd.DataFrame({"SMILES": [smiles]})).mols[0]
            on_bits, counts = rdkit_cpu.fingerprint(mol, spec)
            payload = ",".join(str(int(bit)) for bit in on_bits)
            digests.append(
                {
                    "input": smiles,
                    "n_on_bits": len(on_bits),
                    "counts": counts is not None,
                    "bits_sha256": hashlib.sha256(payload.encode("ascii")).hexdigest(),
                }
            )
        sections[name] = {"spec_hash": spec.hash(), "molecules": digests}
    return sections


def _salt_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for smiles, expected, flag in _SALT_TABLE:
        ds = Dataset(pd.DataFrame({"SMILES": [smiles]}), smiles_col="SMILES")
        REGISTRY.execute("strip_salts", ds, {})
        frame = ds.df
        rows.append(
            {
                "input": smiles,
                "output": frame["SMILES"].iloc[0],
                "expected_output": expected,
                "flag": frame["_rdkitai_salt_flag"].iloc[0],
                "expected_flag": flag,
                "removed": str(frame["_rdkitai_removed_fragments"].iloc[0] or ""),
                "n_failed": int(ds.history[-1].params.get("n_failed", 0)),
            }
        )
    return rows


def _rgroup_rows() -> dict[str, Any]:
    ds = Dataset(pd.DataFrame({"SMILES": list(_RGROUP_INPUT)}), smiles_col="SMILES")
    out = REGISTRY.execute("rgroup_decompose", ds, {"core_smarts": _RGROUP_CORE})
    detail = out.history[-1].params
    frame = out.df
    rows = []
    for index in range(len(frame)):
        rows.append(
            {
                column: (
                    None
                    if frame[column].iloc[index] is None
                    else str(frame[column].iloc[index])
                )
                for column in frame.columns
            }
        )
    return {
        "core_smarts": _RGROUP_CORE,
        "n_output": len(out),
        "n_unmatched": int(detail.get("n_unmatched", 0)),
        "n_failed": int(detail.get("n_failed", 0)),
        "rows": rows,
    }


def _preset_rows() -> dict[str, Any]:
    inputs = {
        "clean-v1": {},
        "triage-v1": {},
        "analog-v1": {"query": "CCO"},
        "screen-v1": {},
    }
    return {
        name: [[op, params] for op, params in presets.resolve(name, **inputs[name])]
        for name in presets.names()
    }


def build_baseline() -> dict[str, Any]:
    """Recompute every pinned section from the live engine."""
    from rdkit import rdBase

    return {
        "rdkit_version": rdBase.rdkitVersion,
        "molecules": list(REFERENCE_MOLECULES),
        "descriptors": _descriptor_rows(),
        "logd": {"pH": list(_LOGD_PH), "rows": _logd_rows()},
        "fingerprints": _fingerprint_rows(),
        "salts": _salt_rows(),
        "rgroup": _rgroup_rows(),
        "presets": _preset_rows(),
    }


def _load() -> dict[str, Any]:
    global _cache
    if _cache is None:
        if not os.path.exists(BASELINE_PATH):
            if not UPDATE:
                raise AssertionError(
                    f"{BASELINE_PATH} is missing; regenerate it with "
                    "RDKITAI_UPDATE_BASELINE=1"
                )
            _cache = build_baseline()
            _write(_cache)
        else:
            with open(BASELINE_PATH, encoding="utf-8") as handle:
                _cache = json.load(handle)
    return _cache


def _write(data: dict[str, Any]) -> None:
    with open(BASELINE_PATH, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _check(section: str, actual: Any) -> None:
    data = _load()
    if UPDATE:
        if data.get(section) != actual:
            data[section] = actual
            _write(data)
        return
    assert data[section] == actual, (
        f"golden section {section!r} changed; review the diff and regenerate with "
        "RDKITAI_UPDATE_BASELINE=1 if the change is intended"
    )


@pytest.fixture(scope="module", autouse=True)
def _prime_baseline():
    _load()


def test_golden_rdkit_version():
    from rdkit import rdBase

    _check("rdkit_version", rdBase.rdkitVersion)


def test_golden_reference_molecules():
    _check("molecules", list(REFERENCE_MOLECULES))


def test_golden_descriptors():
    _check("descriptors", _descriptor_rows())


def test_golden_logd():
    _check("logd", {"pH": list(_LOGD_PH), "rows": _logd_rows()})


def test_golden_fingerprints():
    _check("fingerprints", _fingerprint_rows())


def test_golden_salts():
    _check("salts", _salt_rows())


def test_golden_rgroup():
    _check("rgroup", _rgroup_rows())


def test_golden_presets():
    _check("presets", _preset_rows())


def test_salt_table_matches_its_own_expectations():
    """The baseline is only meaningful if the engine matches the salt table."""
    for row in _salt_rows():
        assert row["output"] == row["expected_output"], row["input"]
        assert row["flag"] == row["expected_flag"], row["input"]
