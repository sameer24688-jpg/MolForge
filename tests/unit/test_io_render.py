"""Tests for engine.io_render (.svg / .png)."""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_render import (
    render_grid_png_bytes,
    render_grid_svg,
    render_png_bytes,
    render_svg,
    write_png,
    write_svg,
)


def _dataset(n: int = 1) -> Dataset:
    return Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CC(=O)O", "CN"] * n}))


def test_svg_is_well_formed_xml():
    ds = _dataset()
    text = render_svg(ds.mols[0])
    assert "<svg" in text
    # Must be parseable XML
    ET.fromstring(text)


def test_png_magic_bytes():
    ds = _dataset()
    data = render_png_bytes(ds.mols[0])
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_grid_of_12_molecules_svg():
    ds = _dataset(3)  # 12 molecules
    text = render_grid_svg(ds.mols, n_per_row=4)
    assert "<svg" in text
    ET.fromstring(text)


def test_grid_of_12_molecules_png():
    ds = _dataset(3)
    data = render_grid_png_bytes(ds.mols, n_per_row=4)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_write_svg():
    ds = _dataset()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "grid.svg"
        n = write_svg(ds, out)
        assert n == 4
        assert "<svg" in out.read_text(encoding="utf-8")


def test_write_png():
    ds = _dataset()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "grid.png"
        n = write_png(ds, out)
        assert n == 4
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
