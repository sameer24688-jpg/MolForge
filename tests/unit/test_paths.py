"""Convertia path resolution for portable / frozen layouts."""

from __future__ import annotations

import pytest

from rdkitai.core.paths import CONVERTIA_AVAILABLE, get_convertia_path, resolve_convertia_path


def test_resolve_convertia_finds_sdf_csv_converter():
    if not CONVERTIA_AVAILABLE:
        pytest.skip("optional Convertia bridge not installed")
    root = resolve_convertia_path()
    assert (root / "sdf_csv_converter").is_dir()
    assert get_convertia_path() == root


def test_bundled_convertia_layout(tmp_path, monkeypatch):
    """Mirrors the portable layout: <bundle>/convertia/sdf_csv_converter/."""
    bundled = tmp_path / "convertia" / "sdf_csv_converter"
    bundled.mkdir(parents=True)
    (bundled / "__init__.py").write_text("", encoding="utf-8")

    monkeypatch.setenv("CONVERTIA_PATH", str(tmp_path / "convertia"))
    # Re-import resolution picks up env via resolve_convertia_path().
    assert resolve_convertia_path() == (tmp_path / "convertia").resolve()
