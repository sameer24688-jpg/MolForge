"""Industrial filter rule sets.

SMARTS-based rule sets load their definitions from
``engine/data/filters/<name>.smarts`` (one SMARTS per line, ``#`` comments
stripped). Property-based rule sets (Rule of Three, Rule of Four, Rule of Xu)
are defined in code. Each rule set is exposed through ``alerts(name, mol)``,
which returns the human-readable violations for one molecule (empty = clean).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

from rdkit import Chem

_DATA_DIR = Path(__file__).resolve().parent / "data" / "filters"

#: SMARTS-based rule sets and their definition files.
SMARTS_RULE_SETS: dict[str, str] = {
    "brenk": "brenk.smarts",
    "nih": "nih.smarts",
    "gsk": "gsk.smarts",
    "nibr": "nibr.smarts",
    "pfizer": "pfizer.smarts",
    "oprea": "oprea.smarts",
    "reos": "reos.smarts",
    "zinc": "zinc.smarts",
    "surechembl": "surechembl.smarts",
}

#: Property-based rule sets.
PROPERTY_RULE_SETS: dict[str, dict[str, float]] = {
    "rule_of_three": {"MW": 300.0, "LogP": 3.0, "HBD": 3.0, "HBA": 3.0,
                      "RotBonds": 3.0, "TPSA": 60.0},
    "rule_of_four": {"MW": 400.0, "LogP": 4.0, "HBD": 4.0, "HBA": 8.0},
    "rule_of_xu": {"MW": 400.0, "LogP": 4.0, "HBD": 4.0, "HBA": 8.0,
                   "TPSA": 120.0, "RotBonds": 8.0},
}

ALL_RULE_SETS = tuple(SMARTS_RULE_SETS) + tuple(PROPERTY_RULE_SETS)

#: ``pains`` is a FilterCatalog catalogue, not a SMARTS file, so it is not a
#: filter *op* (``filter_pains`` already exists) — but it must be available to
#: the alert vocabulary so a scorecard can report it beside the others.
PAINS_RULE_SET = "pains"

#: Every rule set ``alerts()`` understands (PAINS first, most severe).
ALERT_RULE_SETS: tuple[str, ...] = (PAINS_RULE_SET, *ALL_RULE_SETS)

_PAINS_CATALOG = None


def _pains_catalog():
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        from rdkit.Chem import FilterCatalog

        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS_CATALOG = FilterCatalog.FilterCatalog(params)
    return _PAINS_CATALOG


def pains_alerts(mol) -> list[str]:
    """Return the PAINS catalogue entry names that match *mol*."""
    if mol is None:
        return []
    try:
        return [match.GetDescription() for match in _pains_catalog().GetMatches(mol)]
    except Exception:  # noqa: BLE001 — a catalogue failure must not crash a run
        return []


@cache
def _load_smarts(name: str) -> tuple[tuple[Any, str], ...]:
    path = _DATA_DIR / SMARTS_RULE_SETS[name]
    patterns: list[tuple[Any, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        smarts = line.strip()
        if not smarts or smarts.startswith("#"):
            continue
        compiled = Chem.MolFromSmarts(smarts)
        if compiled is not None:
            patterns.append((compiled, smarts))
    return tuple(patterns)


def smarts_alerts(name: str, mol) -> list[str]:
    """Return the SMARTS strings in rule set *name* that match *mol*."""
    if mol is None:
        return []
    return [smarts for compiled, smarts in _load_smarts(name) if mol.HasSubstructMatch(compiled)]


def _properties(mol) -> dict[str, float]:
    from rdkit.Chem import Descriptors, rdMolDescriptors

    return {
        "MW": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "HBD": float(rdMolDescriptors.CalcNumHBD(mol)),
        "HBA": float(rdMolDescriptors.CalcNumHBA(mol)),
        "RotBonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
    }


def property_alerts(name: str, mol) -> list[str]:
    """Return the property violations in rule set *name* for *mol*."""
    if mol is None:
        return []
    thresholds = PROPERTY_RULE_SETS[name]
    props = _properties(mol)
    violations: list[str] = []
    for prop, limit in thresholds.items():
        value = props.get(prop)
        if value is not None and value > limit:
            violations.append(f"{prop}={value:.1f}>{limit:g}")
    return violations


def alerts(name: str, mol) -> list[str]:
    """Return the violations for one molecule under rule set *name*."""
    if name == PAINS_RULE_SET:
        return pains_alerts(mol)
    if name in SMARTS_RULE_SETS:
        return smarts_alerts(name, mol)
    if name in PROPERTY_RULE_SETS:
        return property_alerts(name, mol)
    raise KeyError(f"unknown rule set {name!r}; known: {list(ALERT_RULE_SETS)}")
