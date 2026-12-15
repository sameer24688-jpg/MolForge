"""P4.1/P4.2 — depiction spec, deterministic rendering, and cache keys."""

from __future__ import annotations

import hashlib

import pytest
from rdkit import Chem

from rdkitai.engine.depiction import canonical_smiles, depiction_key
from rdkitai.engine.io_render import (
    PALETTES,
    DepictionSpec,
    highlight_for_smarts,
    render_png_bytes,
    render_spec_png,
    render_spec_svg,
    render_svg,
)

TOLUENE = "Cc1ccccc1"


def _mol(smiles: str):
    return Chem.MolFromSmiles(smiles)


# ---------------------------------------------------------------------------
# P4.1 — DepictionSpec with highlighting
# ---------------------------------------------------------------------------
def test_smarts_highlight_changes_bytes():
    """Exit: a SMARTS match produces a different depiction."""
    mol = _mol(TOLUENE)
    plain = render_spec_svg(mol)
    atoms, bonds = highlight_for_smarts(mol, "c1ccccc1")
    assert atoms and bonds
    highlighted = render_spec_svg(
        mol, DepictionSpec(highlight_atoms=atoms, highlight_bonds=bonds)
    )
    assert highlighted != plain


def test_same_smiles_and_spec_are_byte_identical():
    """Exit: identical ``(SMILES, spec)`` produces identical SVG (I11)."""
    spec = DepictionSpec(size=(240, 200))
    first = render_spec_svg(_mol(TOLUENE), spec)
    second = render_spec_svg(_mol(TOLUENE), spec)
    assert hashlib.sha256(first.encode()).digest() == hashlib.sha256(second.encode()).digest()


def test_png_is_deterministic_and_highlight_aware():
    mol = _mol(TOLUENE)
    assert render_spec_png(mol) == render_spec_png(mol)
    atoms, _ = highlight_for_smarts(mol, "c1ccccc1")
    assert render_spec_png(mol, DepictionSpec(highlight_atoms=atoms)) != render_spec_png(mol)


def test_spec_fields_all_affect_the_depiction():
    mol = _mol(TOLUENE)
    base = render_spec_svg(mol, DepictionSpec())
    assert render_spec_svg(mol, DepictionSpec(size=(320, 320))) != base
    assert render_spec_svg(mol, DepictionSpec(atom_notes=((0, "N1"),))) != base
    # The palette colours highlights, so it only matters when something is highlighted.
    atoms = highlight_for_smarts(mol, "c1ccccc1")[0]
    default_hl = render_spec_svg(mol, DepictionSpec(highlight_atoms=atoms))
    mono_hl = render_spec_svg(mol, DepictionSpec(highlight_atoms=atoms, palette="mono"))
    assert default_hl != base
    assert mono_hl != default_hl


def test_highlight_for_smarts_is_safe_on_bad_input():
    assert highlight_for_smarts(None, "c1ccccc1") == ((), ())
    assert highlight_for_smarts(_mol(TOLUENE), "") == ((), ())
    assert highlight_for_smarts(_mol(TOLUENE), "not a smarts (") == ((), ())
    assert highlight_for_smarts(_mol(TOLUENE), "c1ccncc1") == ((), ())


def test_spec_validation():
    with pytest.raises(ValueError):
        DepictionSpec(size=(0, 100))
    with pytest.raises(ValueError):
        DepictionSpec(palette="not-a-palette")
    with pytest.raises(ValueError):
        DepictionSpec(atom_notes=((-1, "x"),))
    assert "default" in PALETTES


def test_legacy_renderers_still_work():
    mol = _mol(TOLUENE)
    assert "<svg" in render_svg(mol)
    assert render_png_bytes(mol)[:4] == b"\x89PNG"
    assert "<svg" in render_spec_svg(None)


# ---------------------------------------------------------------------------
# P4.2 — Depiction cache key
# ---------------------------------------------------------------------------
def test_depiction_key_is_stable_for_the_same_input():
    spec = DepictionSpec(size=(240, 200))
    assert depiction_key(TOLUENE, spec) == depiction_key(TOLUENE, spec)


def test_depiction_key_survives_reorder_and_equivalent_smiles():
    """Exit: the key does not depend on row position or SMILES spelling."""
    reordered = "c1ccccc1C"  # same molecule, different atom order
    assert canonical_smiles(reordered) == canonical_smiles(TOLUENE)
    assert depiction_key(reordered) == depiction_key(TOLUENE)


def test_depiction_key_changes_with_the_spec():
    atoms, bonds = highlight_for_smarts(_mol(TOLUENE), "c1ccccc1")
    plain = depiction_key(TOLUENE)
    assert depiction_key(TOLUENE, DepictionSpec(highlight_atoms=atoms)) != plain
    assert depiction_key(TOLUENE, DepictionSpec(highlight_bonds=bonds)) != plain
    assert depiction_key(TOLUENE, DepictionSpec(size=(120, 120))) != plain
    assert depiction_key(TOLUENE, DepictionSpec(legend=True)) != plain


def test_depiction_key_spec_field_order_is_irrelevant():
    one = DepictionSpec(highlight_atoms=(3, 1, 2))
    two = DepictionSpec(highlight_atoms=(1, 2, 3))
    assert depiction_key(TOLUENE, one) == depiction_key(TOLUENE, two)


def test_depiction_key_handles_unparseable_smiles():
    assert depiction_key("not-a-molecule(")
    assert depiction_key("") != depiction_key(TOLUENE)
