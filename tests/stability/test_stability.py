"""Stability and malformed-input tests (BUILD_PLAN §6.2, §6.6)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_molecular import read_sdf, read_smiles, write_sdf
from rdkitai.engine.io_tabular import read_csv


# ---------------------------------------------------------------------------
# Encoding test (§6.2.8)
# ---------------------------------------------------------------------------
class TestEncoding:
    def test_utf8_bom_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bom.csv"
            p.write_bytes(b"\xef\xbb\xbfSMILES,MW\nCCO,46.07\n")
            result = read_csv(p)
            assert result.n_loaded == 1
            assert "SMILES" in result.dataset.df.columns

    def test_latin1_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "latin1.csv"
            p.write_bytes("SMILES,Name\nCCO,café\n".encode("latin-1"))
            result = read_csv(p, encoding="latin-1")
            assert result.n_loaded == 1

    def test_crlf_smiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "crlf.smi"
            p.write_bytes(b"CCO\r\nc1ccccc1\r\nCC(=O)O\r\n")
            result = read_smiles(p)
            assert result.n_loaded == 3
            assert result.n_failed == 0


# ---------------------------------------------------------------------------
# Large-file test (§6.2.2) — bounded size for CI speed
# ---------------------------------------------------------------------------
class TestLargeFile:
    def test_10k_smiles_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "big.smi"
            src.write_text("\n".join(["CCO", "c1ccccc1"] * 5000), encoding="utf-8")
            result = read_smiles(src)
            assert result.n_loaded == 10000

    def test_5k_sdf_streaming(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"] * 2500}))
            sdf = Path(tmp) / "big.sdf"
            write_sdf(ds, sdf)
            result = read_sdf(sdf)
            assert result.n_loaded == 5000


# ---------------------------------------------------------------------------
# Failure accounting invariant (§6.4.6)
# ---------------------------------------------------------------------------
class TestFailureAccounting:
    def test_n_input_equals_output_plus_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mixed.smi"
            p.write_text("CCO\nbad_smiles_1\nc1ccccc1\nbad_smiles_2\nCC(=O)O\n", encoding="utf-8")
            result = read_smiles(p)
            assert result.n_attempted == result.n_loaded + result.n_failed
            assert result.n_loaded == 3
            assert result.n_failed == 2


# ---------------------------------------------------------------------------
# Determinism (§6.4.7)
# ---------------------------------------------------------------------------
class TestDeterminism:
    def test_same_pipeline_same_output(self):
        from rdkitai.engine.io_tabular import write_csv

        def run():
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "in.smi"
                src.write_text("CCO\nc1ccccc1\nCC(=O)O\n", encoding="utf-8")
                ds = read_smiles(src).dataset
                REGISTRY.execute("compute_mw", ds, {})
                REGISTRY.execute("sort", ds, {"columns": "MW"})
                out = Path(tmp) / "out.csv"
                write_csv(ds, out)
                return out.read_bytes()

        assert run() == run()


# ---------------------------------------------------------------------------
# Malformed input tests (§6.6)
# ---------------------------------------------------------------------------
class TestMalformed:
    def test_truncated_sdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trunc.sdf"
            p.write_text("CCO\n  1  1  0  0  0\nM  END\n", encoding="utf-8")
            result = read_sdf(p)
            assert result.n_loaded >= 0  # never crashes

    def test_zero_byte_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "empty.smi"
            p.write_bytes(b"")
            result = read_smiles(p)
            assert result.n_loaded == 0

    def test_binary_garbage_smi(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "garbage.smi"
            p.write_bytes(b"\x00\x01\x02\xff\xfe" * 20)
            result = read_smiles(p)
            assert result.n_loaded == 0
            assert result.n_failed > 0

    def test_csv_mismatched_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mismatch.csv"
            p.write_text("SMILES,MW\nCCO\nc1ccccc1,78.11,extra\n", encoding="utf-8")
            result = read_csv(p)
            # Reader must not crash; it reports a clear failure instead
            assert result.n_failed >= 1
            assert result.failures[0].reason

    def test_invalid_valence_smiles_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "valence.smi"
            p.write_text("CCO\nC(F)(F)(F)(F)F\n", encoding="utf-8")  # over-valent C
            result = read_smiles(p)
            assert result.n_failed >= 1


# ---------------------------------------------------------------------------
# Path robustness (§6.2.9)
# ---------------------------------------------------------------------------
class TestPathRobustness:
    def test_path_with_spaces_and_unicode(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "New folder" / "分子"
            folder.mkdir(parents=True)
            src = folder / "compounds.smi"
            src.write_text("CCO\nc1ccccc1\n", encoding="utf-8")
            result = read_smiles(src)
            assert result.n_loaded == 2
            out = folder / "out.csv"
            from rdkitai.engine.io_tabular import write_csv

            write_csv(result.dataset, out)
            assert out.exists()
            assert read_csv(out).n_loaded == 2


# ---------------------------------------------------------------------------
# Crash-recovery / atomic write (§6.2.7)
# ---------------------------------------------------------------------------
class TestAtomicWrite:
    def test_csv_write_is_atomic_on_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))
            out = Path(tmp) / "out.csv"
            from rdkitai.engine.io_tabular import write_csv

            write_csv(ds, out)
            assert out.exists()
            assert not (Path(tmp) / "out.csv.tmp").exists()
            assert "CCO" in out.read_text(encoding="utf-8")

    def test_sdf_write_is_atomic_on_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))
            out = Path(tmp) / "out.sdf"
            write_sdf(ds, out)
            assert out.exists()
            assert not (Path(tmp) / "out.sdf.tmp").exists()
            assert "$$$$" in out.read_text(encoding="utf-8")


# The worker-cancellation test that drove the removed desktop thread is gone.
# Cancellation is now covered by the engine executor tests
# (tests/regression/test_executor.py, tests/regression/test_atomic_cancel.py).
