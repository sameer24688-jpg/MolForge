"""P6.4 — size guardrails: max_rows, the out-of-core switch, thumbnail warning."""

from __future__ import annotations

import pytest

from rdkitai.core.config import get_config
from rdkitai.engine.io_molecular import RowLimitExceededError, read_smiles


@pytest.fixture
def config_override():
    config = get_config()
    saved = {
        "max_rows": config.max_rows,
        "in_memory_row_limit": config.in_memory_row_limit,
        "thumbnails_max_rows": config.thumbnails_max_rows,
        "store_chunk_rows": config.store_chunk_rows,
    }
    try:
        yield config
    finally:
        for name, value in saved.items():
            setattr(config, name, value)


def _write_smiles(path, rows: int) -> None:
    path.write_text("\n".join(["CCO"] * rows) + "\n", encoding="utf-8")


def test_max_rows_is_enforced(tmp_path, config_override):
    path = tmp_path / "big.smi"
    _write_smiles(path, 150)
    config_override.max_rows = 100

    with pytest.raises(RowLimitExceededError, match="max_rows"):
        read_smiles(path)

    result = read_smiles(path, override_max_rows=True)
    assert len(result.dataset) == 150


def test_ui_loaders_honor_the_explicit_large_input_override(tmp_path, config_override):
    from rdkitai.ui.services.dataset_service import load_input, load_path

    path = tmp_path / "big.smi"
    _write_smiles(path, 150)
    config_override.max_rows = 100

    with pytest.raises(RowLimitExceededError):
        load_path(str(path))
    read, label = load_path(str(path), override_max_rows=True)
    assert label == "big.smi"
    assert len(read.dataset) == 150

    with pytest.raises(RowLimitExceededError):
        load_input(path.read_bytes(), path.name, "", "SMILES")
    uploaded, _ = load_input(
        path.read_bytes(), path.name, "", "SMILES", override_max_rows=True
    )
    assert len(uploaded.dataset) == 150


def test_out_of_core_switch_above_the_row_limit(tmp_path, config_override):
    path = tmp_path / "lib.smi"
    _write_smiles(path, 60)
    config_override.in_memory_row_limit = 25
    config_override.store_chunk_rows = 16

    result = read_smiles(path, chunk_rows=16)
    assert result.dataset.out_of_core is True
    assert len(result.dataset) == 60
    assert any("out-of-core store" in warning for warning in result.dataset.warnings)
    assert result.dataset.columns == ["SMILES"]


def test_first_batch_over_the_limit_seeds_the_store(tmp_path, config_override):
    """A batch larger than the limit must seed the store, not append to nothing."""
    path = tmp_path / "one_batch.smi"
    _write_smiles(path, 30)
    config_override.in_memory_row_limit = 0
    config_override.store_chunk_rows = 16

    result = read_smiles(path, chunk_rows=100)
    assert result.dataset.out_of_core is True
    assert len(result.dataset) == 30
    assert result.dataset.smiles_list() == ["CCO"] * 30


def test_small_files_stay_in_memory(tmp_path, config_override):
    path = tmp_path / "small.smi"
    _write_smiles(path, 10)
    config_override.in_memory_row_limit = 250_000

    result = read_smiles(path)
    assert result.dataset.out_of_core is False


def test_thumbnail_warning_above_the_threshold(tmp_path, config_override):
    path = tmp_path / "wide.smi"
    _write_smiles(path, 80)
    config_override.in_memory_row_limit = 250_000
    config_override.thumbnails_max_rows = 50

    result = read_smiles(path)
    assert any("thumbnails are disabled" in warning for warning in result.dataset.warnings)
    assert result.warnings


def test_no_warning_below_the_threshold(tmp_path, config_override):
    path = tmp_path / "ok.smi"
    _write_smiles(path, 20)
    config_override.in_memory_row_limit = 250_000
    config_override.thumbnails_max_rows = 500_000

    result = read_smiles(path)
    assert result.dataset.warnings == []
