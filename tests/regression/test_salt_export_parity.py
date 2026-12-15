"""P1.1 — the exported pipeline reproduces the same SMILES as the engine.

The generated script must apply the full standardization chain (cleanup,
SaltRemover, LargestFragmentChooser, Uncharger) and leave inorganic rows
unchanged, matching the engine's output SMILES exactly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.io_molecular import read_smiles
from rdkitai.engine.io_tabular import write_csv
from rdkitai.project.script_export import export_pipeline

_SMILES = [
    "[Na+].[O-]c1ccccc1",
    "CC[N+](C)(C)C.Cc1ccc(cc1)S(=O)(=O)[O-]",
    "CCO.Cl",
    "CC(=O)[O-].[Na+]",
    "[Cl-].C[NH3+]",
    "CC(=O)O.NCCO",
    "[Mg+2].[Cl-].[Cl-]",
    "O=S(=O)([O-])c1ccccc1.[K+]",
    "CC(=O)[O-].[NH4+]",
    "c1ccccc1.O",
    "[K+].[Cl-]",
    "C[N+](C)(C)C",
]


def test_salt_export_parity(tmp_path: Path):
    src = tmp_path / "in.smi"
    src.write_text("\n".join(_SMILES) + "\n", encoding="utf-8")

    ds = read_smiles(src).dataset
    REGISTRY.execute("strip_salts", ds, {})
    engine_out = tmp_path / "engine.csv"
    write_csv(ds, engine_out)

    script = export_pipeline(ds, tmp_path / "out.csv", input_path=src)
    result = subprocess.run(
        [sys.executable, str(script), str(src), str(tmp_path / "script.csv")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    engine_smiles = pd.read_csv(engine_out)["SMILES"].tolist()
    script_smiles = pd.read_csv(tmp_path / "script.csv")["SMILES"].tolist()
    assert script_smiles == engine_smiles
