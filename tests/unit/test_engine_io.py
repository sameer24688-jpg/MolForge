"""Tests for engine IO modules."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from rdkitai.engine.io_chemdraw import read_cdx, read_cdxml
from rdkitai.engine.io_molecular import read_mol, read_sdf, read_smiles, write_sdf, write_smiles
from rdkitai.engine.io_tabular import read_csv, read_tsv, write_csv, write_tsv

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


# ====================================================================
# Molecular I/O
# ====================================================================
class TestReadSmiles:
    def test_basic(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "test.smi", "CCO\nc1ccccc1\nCC(=O)O\n")
            result = read_smiles(p)
            assert result.n_loaded == 3
            assert result.n_failed == 0
            assert result.dataset.df["SMILES"].iloc[0] == "CCO"

    def test_with_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "test.smi", "SMILES\nCCO\nc1ccccc1\n")
            result = read_smiles(p, has_header=True)
            assert result.n_loaded == 2
            assert result.n_failed == 0

    def test_bad_records_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "test.smi", "CCO\nnot_a_smiles_xyz\nc1ccccc1\nX123\n")
            result = read_smiles(p)
            assert result.n_loaded == 2
            assert result.n_failed == 2
            assert len(result.failures) == 2

    def test_empty_line_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "test.smi", "\nCCO\n\nc1ccccc1\n\n")
            result = read_smiles(p)
            assert result.n_loaded == 2

    def test_space_separated_name_becomes_a_column(self):
        """`SMILES name` is the standard .smi layout; the name is not structure."""
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "test.smi", "CCO ethanol\nc1ccccc1 benzene\n")
            result = read_smiles(p)
            assert result.dataset.df["SMILES"].tolist() == ["CCO", "c1ccccc1"]
            assert result.dataset.df["Name"].tolist() == ["ethanol", "benzene"]

    def test_tab_separated_name_and_names_with_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "test.smi", "CCO\tethyl alcohol\n")
            result = read_smiles(p)
            assert result.dataset.df["Name"].iloc[0] == "ethyl alcohol"

    def test_bare_smiles_file_has_no_name_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "test.smi", "CCO\nc1ccccc1\n")
            assert read_smiles(p).dataset.columns == ["SMILES"]


class TestWriteSmiles:
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            content = "CCO\nc1ccccc1\nCC(=O)O\nCCN(CC)CC\n"
            p = _write(Path(tmp) / "in.smi", content)
            ds = read_smiles(p).dataset
            out = Path(tmp) / "out.smi"
            n = write_smiles(ds, out)
            assert n == 4
            back = read_smiles(out)
            assert back.n_loaded == 4


# ====================================================================
# Tabular I/O
# ====================================================================
class TestReadCSV:
    def test_basic_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "test.csv", "SMILES,MW\nCCO,46.07\nc1ccccc1,78.11\n")
            result = read_csv(p)
            assert result.n_loaded == 2
            assert "MW" in result.dataset.df.columns

    def test_tsv(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "test.tsv", "SMILES\tMW\nCCO\t46.07\nc1ccccc1\t78.11\n")
            result = read_tsv(p)
            assert result.n_loaded == 2

    def test_cp1252_falls_back_instead_of_dropping_the_table(self):
        """Excel writes cp1252: one accented name must not lose every row."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "excel.csv"
            p.write_bytes(b"SMILES,name\r\nCCO,Ethanol\r\nCC(=O)O,Acide ac\xe9tique\r\n")
            result = read_csv(p)
            assert result.n_loaded == 2
            assert result.dataset.df["name"].iloc[1] == "Acide acétique"
            assert any("cp1252" in w for w in result.warnings)

    def test_utf8_is_not_penalised_by_the_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "utf8.csv", "SMILES,name\nCCO,éthanol ✓\n")
            result = read_csv(p)
            assert result.n_loaded == 1
            assert result.warnings == []

    def test_utf8_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bom.csv"
            p.write_bytes(b"\xef\xbb\xbfSMILES,MW\nCCO,46.07\n")
            result = read_csv(p)
            assert result.n_loaded == 1
            assert "SMILES" in result.dataset.df.columns


class TestReadMol:
    def test_mol_nonexistent(self):
        result = read_mol("nonexistent.mol")
        assert result.n_failed == 1


class TestWriteSDF:
    def test_sdf_roundtrip(self):

        with tempfile.TemporaryDirectory() as tmp:
            content = "\n".join(["CCO", "c1ccccc1", "CC(=O)O", "CN"])
            p = _write(Path(tmp) / "in.smi", content)
            ds = read_smiles(p).dataset
            out = Path(tmp) / "out.sdf"
            n = write_sdf(ds, out)
            assert n == 4
            assert out.exists()
            back = read_sdf(out)
            assert back.n_loaded == 4


class TestWriteCSV:
    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "in.csv", "SMILES,MW\nCCO,46.07\nc1ccccc1,78.11\n")
            ds = read_csv(p).dataset
            out = Path(tmp) / "out.csv"
            write_csv(ds, out)
            back = read_csv(out)
            assert back.n_loaded == 2

    def test_tsv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp) / "in.tsv", "SMILES\tMW\nCCO\t46.07\nc1ccccc1\t78.11\n")
            ds = read_tsv(p).dataset
            out = Path(tmp) / "out.tsv"
            write_tsv(ds, out)
            back = read_tsv(out)
            assert back.n_loaded == 2

    def test_formula_cells_are_neutralised(self):
        """A compound name is data, but Excel would execute `=...` on open."""
        from rdkitai.engine.dataset import Dataset

        payload = '=HYPERLINK("http://example.invalid","click")'
        ds = Dataset(pd.DataFrame({"SMILES": ["CCO"], "Name": [payload]}))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.csv"
            write_csv(ds, out)
            text = out.read_text(encoding="utf-8")
        assert "'=HYPERLINK" in text
        assert not text.startswith("SMILES,Name\nCCO,=")

    def test_numeric_values_are_not_escaped(self):
        from rdkitai.engine.dataset import Dataset

        ds = Dataset(
            pd.DataFrame(
                {
                    "SMILES": ["CCO", "CCO", "CCO"],
                    "score": ["-1.5", "-2+3", "@SUM(1)"],
                }
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.csv"
            write_csv(ds, out)
            text = out.read_text(encoding="utf-8")
        assert "-1.5" in text and "'-1.5" not in text
        assert "'-2+3" in text
        assert "'@SUM(1)" in text

    def test_guard_can_be_disabled(self):
        from rdkitai.engine.dataset import Dataset

        ds = Dataset(pd.DataFrame({"SMILES": ["CCO"], "Name": ["=1+1"]}))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.csv"
            write_csv(ds, out, guard_formulas=False)
            assert "CCO,=1+1" in out.read_text(encoding="utf-8")


# ====================================================================
# ChemDraw I/O
# ====================================================================
class TestReadCDXML:
    def test_parses_committed_cdxml_fixture(self):
        test_file = FIXTURES / "mini.cdxml"
        assert test_file.exists(), f"Test file not found: {test_file}"
        result = read_cdxml(test_file)
        assert result.n_loaded == 10, f"Failed: {result.failures}"
        assert len(result.dataset) == 10
        assert "SMILES" in result.dataset.df.columns


class TestReadCDX:
    def test_no_openbabel_reports_gracefully(self):
        result = read_cdx("nonexistent.cdx")
        assert result.n_loaded == 0
        assert len(result.failures) >= 1
        assert "OpenBabel" in result.failures[0].reason

    def test_reads_committed_cdx_fixture(self):
        pytest.importorskip("openbabel")
        from rdkitai.core.paths import CONVERTIA_AVAILABLE

        if not CONVERTIA_AVAILABLE:
            pytest.skip("Convertia bridge not available for binary .cdx")
        result = read_cdx(FIXTURES / "mini.cdx")
        assert result.n_loaded >= 1
        assert "SMILES" in result.dataset.df.columns


@pytest.mark.parametrize("header", ["smiles", "Smiles", "CanonicalSMILES"])
def test_read_csv_accepts_common_smiles_headers(tmp_path, header):
    path = tmp_path / "in.csv"
    path.write_text(f"{header},name\nCCO,ethanol\nc1ccccc1,benzene\n", encoding="utf-8")
    result = read_csv(path)
    assert result.failures == []
    assert result.dataset.smiles_col == header
    assert len(result.dataset) == 2


def test_read_csv_ambiguous_smiles_headers_fail_closed(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text("IsomericSMILES,CanonicalSMILES\nCCO,CCO\n", encoding="utf-8")
    result = read_csv(path)
    assert any("not found" in failure.reason for failure in result.failures)
