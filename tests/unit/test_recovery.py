"""GR.6 — recovery file never stores structures."""

from __future__ import annotations

from pathlib import Path

from rdkitai.project.recovery import read_recovery, write_recovery


def test_recovery_atomic_and_structure_free(tmp_path: Path):
    path = tmp_path / "session.json"
    session = {
        "input_path": "D:/lib.smi",
        "resolved_ops": [{"op": "compute_mw", "params": {}}],
        "row_count": 12,
        "SMILES": "CCO",  # must be ignored by writer
    }
    write_recovery(path, session, ui_state={"theme": "dark"})
    data = read_recovery(path)
    assert data["input_path"].endswith("lib.smi")
    assert data["op_names"] == ["compute_mw"]
    assert data["row_count"] == 12
    assert "SMILES" not in data
    assert data["ui_state"]["theme"] == "dark"
