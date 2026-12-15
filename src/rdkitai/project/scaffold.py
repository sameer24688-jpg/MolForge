"""Scaffold a new chemistry project: README, CHEMISTRY_POLICY, and env files."""

from __future__ import annotations

from pathlib import Path

from rdkitai.project.config_io import write_json, write_toml, write_yaml


def scaffold_project(
    root: str | Path,
    project_name: str,
    description: str = "",
    author: str = "",
) -> dict[str, Path]:
    """Create a new chemistry project directory with standard files.

    Returns a mapping of file kind -> path for the files written.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    name_slug = project_name.replace(" ", "-").lower()
    written: dict[str, Path] = {}

    # README.md
    readme = root / "README.md"
    readme.write_text(
        f"# {project_name}\n\n{description or 'A medicinal chemistry project.'}\n",
        encoding="utf-8",
    )
    written["readme"] = readme

    # CHEMISTRY_POLICY.md
    policy = root / "CHEMISTRY_POLICY.md"
    policy.write_text(
        "# Chemistry Policy\n\n"
        "All computational results are hypotheses to confirm experimentally.\n"
        "Nothing in this project is validated for clinical, diagnostic, or "
        "regulatory use.\n",
        encoding="utf-8",
    )
    written["chemistry_policy"] = policy

    # requirements.txt
    req = root / "requirements.txt"
    req.write_text("rdkit>=2026.9\npandas>=2.0\n", encoding="utf-8")
    written["requirements"] = req

    # environment.yml
    env = {
        "name": name_slug,
        "channels": ["conda-forge"],
        "dependencies": ["python>=3.12", "rdkit>=2026.9", "pandas>=2.0", "pip"],
    }
    env_path = root / "environment.yml"
    write_yaml(env_path, env)
    written["environment"] = env_path

    # pyproject.toml
    pyproject = {
        "build-system": {"requires": ["setuptools>=75"], "build-backend": "setuptools.build_meta"},
        "project": {
            "name": name_slug,
            "version": "0.1.0",
            "description": description or project_name,
            "requires-python": ">=3.12",
            "dependencies": ["rdkit>=2026.9", "pandas>=2.0"],
        },
    }
    if author:
        pyproject["project"]["authors"] = [{"name": author}]
    pyproject_path = root / "pyproject.toml"
    write_toml(pyproject_path, pyproject)
    written["pyproject"] = pyproject_path

    # project.json — RDKitAI-specific metadata
    meta = {
        "project_name": project_name,
        "description": description,
        "author": author,
        "smiles_column": "SMILES",
        "privacy_tier": "strict",
    }
    meta_path = root / "project.json"
    write_json(meta_path, meta)
    written["metadata"] = meta_path

    return written
