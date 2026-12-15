"""Tests for engine.sniffer."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rdkitai.engine.sniffer import sniff_txt


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


class TestSniffSmilesList:
    def test_pure_smiles_file(self):
        content = "\n".join(
            ["CCO", "c1ccccc1", "CC(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CCCCCC"]
            + ["C#N", "CCN(CC)CC", "C1CCCCC1", "Clc1ccc(Cl)cc1", "BrC1=CC=C(C=C1)C(F)(F)F"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "mols.txt", content)
            assert sniff_txt(path) == "smiles_list"

    def test_smiles_with_blanks_and_comments(self):
        content = "# My compound library\nCCO\n\nc1ccccc1\n# next batch\nCC(=O)O\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "mols.txt", content)
            assert sniff_txt(path) == "smiles_list"


class TestSniffRequirements:
    def test_requirements_txt(self):
        content = "\n".join(
            [
                "rdkit==2026.9.1",
                "pandas>=2.0",
                "streamlit>=1.40",
                "numpy<=2.5",
                "openai>=1.0,<2.0",
                "# this is a comment",
                "",
                "keyring>=24.0",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "requirements.txt", content)
            assert sniff_txt(path) == "requirements"


class TestSniffUnknown:
    def test_ambiguous_file(self):
        content = "Hello world\nThis is text\nNo SMILES here\nJust words"
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "notes.txt", content)
            assert sniff_txt(path) == "unknown"

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "empty.txt", "")
            assert sniff_txt(path) == "unknown"
