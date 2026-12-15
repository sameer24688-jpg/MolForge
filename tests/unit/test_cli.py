"""Tests for the headless CLI entry point."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from rdkitai.cli import build_parser


def test_help_parser():
    parser = build_parser()
    args = parser.parse_args(["convert", "a.smi", "b.sdf"])
    assert args.command == "convert"
    assert args.input == "a.smi"


def test_cli_help_subprocess():
    result = subprocess.run(
        [sys.executable, "-m", "rdkitai.cli", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "convert" in result.stdout


def test_cli_conversion_headless():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.smi"
        src.write_text("CCO\nc1ccccc1\nCC(=O)O\n", encoding="utf-8")
        out = Path(tmp) / "out.sdf"
        result = subprocess.run(
            [sys.executable, "-m", "rdkitai.cli", "convert", str(src), str(out)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert out.exists()
        assert out.read_text(encoding="utf-8").count("$$$$") == 3


def test_cli_properties_headless():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.smi"
        src.write_text("CCO\n", encoding="utf-8")
        out = Path(tmp) / "out.csv"
        result = subprocess.run(
            [sys.executable, "-m", "rdkitai.cli", "properties", str(src), str(out)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        text = out.read_text(encoding="utf-8")
        assert "MolecularWeight" in text


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "rdkitai.cli", *args],
        capture_output=True,
        text=True,
    )


def test_cli_missing_input_exits_nonzero_without_traceback():
    with tempfile.TemporaryDirectory() as tmp:
        result = _run("convert", str(Path(tmp) / "absent.smi"), str(Path(tmp) / "out.sdf"))
        assert result.returncode == 1
        assert "cannot read" in result.stderr
        assert "Traceback" not in result.stderr


def test_cli_unreadable_csv_exits_nonzero():
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(
            "convert", str(Path(tmp) / "absent.csv"), str(Path(tmp) / "out.csv")
        )
        assert result.returncode == 1
        assert "no usable rows" in result.stderr


def test_cli_all_rows_failing_exits_nonzero_and_writes_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "bad.smi"
        src.write_text("not_a_smiles\nC1CC\n", encoding="utf-8")
        out = Path(tmp) / "out.sdf"
        result = _run("convert", str(src), str(out))
        assert result.returncode == 1
        assert "no usable rows" in result.stderr
        assert not out.exists()


def test_cli_reads_excel_cp1252_csv():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "excel.csv"
        src.write_bytes(b"SMILES,name\r\nCCO,Acide ac\xe9tique\r\n")
        out = Path(tmp) / "out.csv"
        result = _run("convert", str(src), str(out))
        assert result.returncode == 0, result.stderr
        assert "Acide acétique" in out.read_text(encoding="utf-8")


def test_cli_writes_cdxml_and_mol():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.smi"
        src.write_text("CCO\nc1ccccc1\n", encoding="utf-8")
        cdxml = Path(tmp) / "out.cdxml"
        assert _run("convert", str(src), str(cdxml)).returncode == 0
        assert "<CDXML" in cdxml.read_text(encoding="utf-8")

        mol = Path(tmp) / "one.mol"
        one = Path(tmp) / "one.smi"
        one.write_text("CCO\n", encoding="utf-8")
        assert _run("convert", str(one), str(mol)).returncode == 0
        assert "V2000" in mol.read_text(encoding="utf-8")


def test_cli_refuses_mol_for_multiple_rows():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.smi"
        src.write_text("CCO\nc1ccccc1\n", encoding="utf-8")
        result = _run("convert", str(src), str(Path(tmp) / "out.mol"))
        assert result.returncode == 1
        assert ".mol holds one molecule" in result.stderr
