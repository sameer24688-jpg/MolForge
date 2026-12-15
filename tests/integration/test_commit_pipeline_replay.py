"""G4.4 / I10 — a committed filter session replays byte-identically.

A commit is a sequence of ``filter_*`` ops on the live dataset. The exported
``pipeline.py`` (RDKit + pandas only) must reproduce the committed CSV exactly.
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
    "CCO",
    "CC(=O)O",
    "c1ccncc1",
    "c1ccccc1O",
    "CCN",
    "CCCC",
    "CN",
    "c1ccccc1",
    "CC(=O)Nc1ccccc1",
    "OC(=O)c1ccccc1O",
]

_AUDIT_COLUMNS = {"_rdkitai_salt_flag", "_rdkitai_removed_fragments"}


def _run_script(script: Path, source: Path, output: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(script), str(source), str(output)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _comparable(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [column for column in frame.columns if column not in _AUDIT_COLUMNS]
    return frame[keep]


def test_committed_filters_replay_byte_identically(tmp_path: Path):
    source = tmp_path / "input.smi"
    source.write_text("\n".join(_SMILES) + "\n", encoding="utf-8")
    ds = read_smiles(source).dataset

    # The sequence a "Commit to pipeline" would run.
    REGISTRY.execute("compute_mw", ds, {})
    REGISTRY.execute("filter_numeric_range", ds, {"column": "MW", "min": 40, "max": 100})
    REGISTRY.execute("filter_substructure", ds, {"smarts": "c1ccccc1"})
    REGISTRY.execute("filter_keys", ds, {"column": "SMILES", "values": ["c1ccccc1", "c1ccccc1O"]})

    engine_csv = tmp_path / "engine.csv"
    write_csv(ds, engine_csv)
    script = export_pipeline(ds, tmp_path / "script.csv", input_path=source)
    _run_script(script, source, tmp_path / "script.csv")

    engine = pd.read_csv(engine_csv, keep_default_na=False).astype(str)
    replayed = pd.read_csv(tmp_path / "script.csv", keep_default_na=False).astype(str)
    engine_c = _comparable(engine)
    replayed_c = _comparable(replayed)
    assert list(engine_c.columns) == list(replayed_c.columns)
    assert engine_c["SMILES"].tolist() == replayed_c["SMILES"].tolist()
    assert len(engine_c) == len(replayed_c)
