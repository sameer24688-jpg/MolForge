"""Export a session as a Jupyter notebook (one cell per operation)."""

from __future__ import annotations

from pathlib import Path

import nbformat

from rdkitai.engine.dataset import Dataset
from rdkitai.project import script_export


def build_notebook(dataset: Dataset, input_path: str | Path | None = None) -> nbformat.NotebookNode:
    """Build a notebook that reproduces the dataset history top to bottom."""
    import nbformat as nbf

    input_path = Path(input_path or dataset.provenance.get("source", "input.smi"))

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    intro = (
        f"# MolForge exported pipeline\n\n"
        f"Reproduces a {len(dataset.history)}-step session starting from "
        f"`{input_path.name}`. Execute the cells top to bottom."
    )
    stale = dataset.stale_columns()
    if stale:
        intro += (
            "\n\n> **⚠ Stale derived columns:** "
            + ", ".join(stale)
            + " — computed before a molecule transform."
        )
    nb.cells.append(nbf.v4.new_markdown_cell(intro))
    nb.cells.append(
        nbf.v4.new_code_cell(
            "import pandas as pd\n"
            "from rdkit import Chem\n"
            "from rdkit.Chem import Descriptors, inchi, rdMolDescriptors\n"
            "from rdkit.Chem.MolStandardize import rdMolStandardize\n"
            f"input_path = {str(input_path)!r}\n"
            "with open(input_path, encoding='utf-8') as fh:\n"
            "    smiles = [ln.strip() for ln in fh if ln.strip()]\n"
            "mols = [Chem.MolFromSmiles(s) for s in smiles]\n"
            "df = pd.DataFrame({'SMILES': smiles})\n"
            "df.head()"
        )
    )

    for i, op in enumerate(dataset.history, start=1):
        nb.cells.append(nbf.v4.new_markdown_cell(f"### Step {i}: {op.name}\n\n{op.params}"))
        snippet = script_export.emit_step(op.name, op.params)
        nb.cells.append(nbf.v4.new_code_cell(snippet))

    nb.cells.append(nbf.v4.new_markdown_cell("## Export\n\nWrite the final table to `output.csv`."))
    nb.cells.append(nbf.v4.new_code_cell("df.to_csv('output.csv', index=False)\ndf.shape"))
    return nb


def export_notebook(
    dataset: Dataset,
    path: str | Path,
    input_path: str | Path | None = None,
) -> Path:
    """Write a validated .ipynb for *dataset*."""
    path = Path(path)
    nb = build_notebook(dataset, input_path=input_path)
    nbformat.validate(nb)
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(path))
    return path
