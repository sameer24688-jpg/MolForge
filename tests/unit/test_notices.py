"""P8.6 - every runtime dependency has a third-party notice row.

The README table is the shipped notice file (it is copied next to the
executable by both build scripts), so it must cover every dependency that a
release artefact actually contains.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

#: Distribution name -> the name used in the notices table.
DISPLAY_NAME = {
    "rdkit": "RDKit",
    "streamlit": "Streamlit",
    "plotly": "Plotly",
    "pandas": "pandas",
    "numpy": "NumPy",
    "pyyaml": "PyYAML",
    "nbformat": "nbformat",
    "tomli-w": "tomli-w",
    "openai": "openai",
    "keyring": "keyring",
    "tqdm": "tqdm",
    "jsonschema": "jsonschema",
    "pyarrow": "pyarrow",
    "fpsim2": "FPSim2",
    "cupy-cuda12x": "CuPy",
}

_VERSION_RE = re.compile(r"[<>=!~\[; ].*$")


def _distribution_name(requirement: str) -> str:
    return _VERSION_RE.sub("", requirement).strip()


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _notices_table() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    marker = "## Third-party notices"
    assert marker in text, "README must document third-party notices"
    return text.split(marker, 1)[1]


def _runtime_requirements() -> list[str]:
    project = _pyproject()["project"]
    names = [_distribution_name(req) for req in project["dependencies"]]
    names += ["numpy"]  # transitive, but shipped in every artefact
    for extra, requirements in project.get("optional-dependencies", {}).items():
        if extra == "dev":  # test tooling never ships in a release artefact
            continue
        names += [_distribution_name(req) for req in requirements]
    return sorted({name for name in names if name})


@pytest.mark.parametrize("requirement", _runtime_requirements())
def test_every_runtime_dependency_has_a_notice_row(requirement: str):
    table = _notices_table()
    name = DISPLAY_NAME.get(requirement.lower(), requirement)
    assert name in table, f"{requirement!r} has no row in the notices table"


def test_optional_extras_are_declared_in_the_table():
    table = _notices_table()
    for extra in _pyproject()["project"].get("optional-dependencies", {}):
        if extra == "dev":
            continue
        assert f"[{extra}]" in table, f"extra {extra!r} is not documented"


def test_every_notice_row_names_a_licence():
    rows = [
        line
        for line in _notices_table().splitlines()
        if line.startswith("|") and "---" not in line and "Component" not in line
    ]
    assert rows, "the notices table is empty"
    for row in rows:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert len(cells) >= 3, row
        assert cells[1], f"no licence for {cells[0]}"
        assert cells[2], f"no notice text for {cells[0]}"


def test_dependencies_are_registry_only():
    """Privacy: installing the app must never fetch code from a URL or VCS."""
    for requirement in _runtime_requirements():
        assert "://" not in requirement and "@" not in requirement


def test_licence_file_exists():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "Permission is hereby granted, free of charge" in text
