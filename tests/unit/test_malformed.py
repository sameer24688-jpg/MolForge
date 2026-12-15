"""P8.3 - fuzz / malformed input suite.

Every malformed input must either load or fail with a recorded reason. No
reader may raise: a truncated SDF, undecodable bytes, a 10 MB line or a
10 000-atom molecule is data, not a crash.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_molecular import read_sdf, read_smiles, write_sdf
from rdkitai.engine.io_tabular import read_csv

_GOOD = ["CCO", "c1ccccc1"]
_BAD = ["not_a_smiles", "C(((", "[Xx]"]


def _write_bytes(tmp_path: Path, name: str, payload: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(payload)
    return path


def _assert_clean(result) -> None:
    """No exception reached us, and every failure carries a reason."""
    assert result.n_failed >= 0
    for failure in result.failures:
        assert failure.reason, "a parse failure must always carry a reason"


def test_truncated_sdf_records_a_failure(tmp_path: Path):
    source = tmp_path / "full.sdf"
    write_sdf(Dataset(pd.DataFrame({"SMILES": _GOOD}), smiles_col="SMILES"), source)
    payload = source.read_bytes()
    truncated = _write_bytes(tmp_path, "truncated.sdf", payload[: len(payload) // 2])

    result = read_sdf(truncated)
    _assert_clean(result)
    assert result.n_attempted >= 1
    assert len(result.dataset) >= 1
    assert result.n_failed >= 1


def test_invalid_smiles_are_counted_not_raised(tmp_path: Path):
    path = _write_bytes(tmp_path, "mixed.smi", "\n".join(_BAD + _GOOD).encode("utf-8"))

    result = read_smiles(path)
    _assert_clean(result)
    assert len(result.dataset) == len(_GOOD)
    assert result.n_failed == len(_BAD)
    assert result.n_attempted == len(_BAD) + len(_GOOD)
    assert {row["SMILES"] for row in result.dataset.df.to_dict("records")} == set(_GOOD)


def test_empty_file_loads_as_an_empty_dataset(tmp_path: Path):
    path = _write_bytes(tmp_path, "empty.smi", b"")

    result = read_smiles(path)
    _assert_clean(result)
    assert len(result.dataset) == 0
    assert result.n_failed == 0


def test_whitespace_only_file_loads_as_an_empty_dataset(tmp_path: Path):
    path = _write_bytes(tmp_path, "blank.smi", b"\n \r\n\t\n")

    result = read_smiles(path)
    _assert_clean(result)
    assert len(result.dataset) == 0


def test_utf8_bom_does_not_hide_the_first_record(tmp_path: Path):
    path = _write_bytes(tmp_path, "bom.smi", b"\xef\xbb\xbf" + b"CCO\nc1ccccc1\n")

    result = read_smiles(path)
    _assert_clean(result)
    assert len(result.dataset) == 2


def test_utf16_file_is_decoded_or_reported(tmp_path: Path):
    path = _write_bytes(tmp_path, "utf16.smi", "CCO\nc1ccccc1\n".encode("utf-16"))

    result = read_smiles(path)
    _assert_clean(result)
    assert len(result.dataset) == 2


def test_utf16_csv_is_decoded(tmp_path: Path):
    path = _write_bytes(
        tmp_path, "utf16.csv", "SMILES,TAG\nCCO,a\nc1ccccc1,b\n".encode("utf-16")
    )

    result = read_csv(path, encoding="utf-16")
    _assert_clean(result)
    assert len(result.dataset) == 2
    assert "TAG" in result.dataset.df.columns


def test_crlf_line_endings_are_stripped(tmp_path: Path):
    path = _write_bytes(tmp_path, "crlf.smi", b"CCO\r\nc1ccccc1\r\n")

    result = read_smiles(path)
    _assert_clean(result)
    assert result.dataset.df["SMILES"].tolist() == _GOOD


def test_ten_megabyte_single_line_is_rejected_not_crashed(tmp_path: Path):
    payload = b"X" * (10 * 1024 * 1024) + b"\nCCO\n"
    path = _write_bytes(tmp_path, "huge_line.smi", payload)

    result = read_smiles(path)
    _assert_clean(result)
    assert len(result.dataset) == 1
    assert result.n_failed == 1


def test_molecule_with_ten_thousand_atoms(tmp_path: Path):
    """A 10 000-atom chain is rejected, never written (stack overflow risk)."""
    giant = "C" * 10_000
    path = _write_bytes(tmp_path, "giant.smi", (giant + "\nCCO\n").encode("utf-8"))

    result = read_smiles(path)
    _assert_clean(result)
    assert len(result.dataset) == 1
    assert result.n_failed == 1
    assert "atoms" in result.failures[0].reason

    ds = result.dataset
    REGISTRY.execute("sanitize", ds, {})
    REGISTRY.execute("compute_mw", ds, {})
    assert float(ds.df["MW"].iloc[0]) > 0


def test_oversized_molecule_from_a_dataframe_fails_the_op_not_the_process():
    """The guard also protects ops when a giant arrives outside the loaders."""
    ds = Dataset(pd.DataFrame({"SMILES": ["C" * 10_000, "CCO"]}), smiles_col="SMILES")
    REGISTRY.execute("sanitize", ds, {})
    assert ds.history[-1].params["n_failed"] == 1
    REGISTRY.execute("compute_mw", ds, {})
    assert pd.isna(ds.df["MW"].iloc[0])
    assert float(ds.df["MW"].iloc[1]) > 0


def test_nan_only_descriptor_columns_do_not_crash_ops(tmp_path: Path):
    path = _write_bytes(tmp_path, "nan.csv", b"SMILES,MW\nCCO,\nCCN,\n")

    result = read_csv(path)
    _assert_clean(result)
    assert len(result.dataset) == 2

    ds = result.dataset
    REGISTRY.execute("sort", ds, {"columns": ["MW"], "ascending": True})
    REGISTRY.execute("compute_mw", ds, {})
    REGISTRY.execute("filter_lipinski", ds, {})
    assert len(ds) == 2

    nanable = Dataset(pd.DataFrame({"SMILES": ["CCO"], "MW": [float("nan")]}))
    REGISTRY.execute("filter_lipinski", nanable, {})
    assert len(nanable) in (0, 1)


def test_csv_without_a_smiles_column_is_reported(tmp_path: Path):
    path = _write_bytes(tmp_path, "nosmiles.csv", b"NAME,VALUE\na,1\nb,2\n")

    result = read_csv(path, smiles_col="SMILES")
    _assert_clean(result)
    assert result.failures
    assert "SMILES" in result.failures[0].reason
    assert len(result.dataset) == 0


def test_csv_with_a_ragged_row_never_raises(tmp_path: Path):
    path = _write_bytes(tmp_path, "ragged.csv", b"SMILES,TAG\nCCO,a,b,c\nc1ccccc1,b\n")

    result = read_csv(path)
    # Either the whole table loads or the tokenizer error is reported, never a raise.
    if result.failures:
        assert all(failure.reason for failure in result.failures)
    else:
        assert len(result.dataset) >= 1


def test_binary_garbage_is_reported(tmp_path: Path):
    path = _write_bytes(tmp_path, "garbage.smi", bytes(range(256)) * 64)

    result = read_smiles(path)
    _assert_clean(result)
    assert len(result.dataset) == 0
    assert result.n_failed >= 1


@pytest.mark.parametrize("payload", [b"\x00" * 4096, b"\xff\xfe\x00", b"\r\n\r\n"])
def test_degenerate_payloads_never_raise(tmp_path: Path, payload: bytes):
    path = _write_bytes(tmp_path, "degenerate.smi", payload)

    result = read_smiles(path)
    _assert_clean(result)
