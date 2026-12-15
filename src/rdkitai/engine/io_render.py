"""Render molecular structures to SVG and PNG.

SVG is the preferred format for publication use because it scales without
rasterizing. PNG is produced via Cairo. All rendering is done off the UI
thread by callers; this module is pure and has no Qt dependency.

Depictions are a *view* of ``(SMILES, DepictionSpec)`` — never data (decision
D3). The same pair always produces the same bytes (invariant I11), so the
depiction cache key in :mod:`rdkitai.engine.depiction` can be trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdkitai.engine.dataset import Dataset

#: Default highlight colours, keyed by palette name (hex strings for RDKit).
PALETTES: dict[str, tuple[str, ...]] = {
    "default": ("#ffd400", "#66ccff", "#ff7f7f", "#9be59b", "#c39bff"),
    "mono": ("#ffd400",),
}

_DEFAULT_PALETTE = "default"


@dataclass(frozen=True)
class DepictionSpec:
    """Everything that determines a depiction, and nothing else.

    The tuple/dict fields are immutable enough to hash by value: the depiction
    cache key is derived from ``smiles + spec`` (P4.2), so two specs that
    differ in any rendering-relevant field must produce different keys.
    """

    size: tuple[int, int] = (300, 300)
    highlight_atoms: tuple[int, ...] = ()
    highlight_bonds: tuple[int, ...] = ()
    palette: str = _DEFAULT_PALETTE
    atom_notes: tuple[tuple[int, str], ...] = ()
    legend: bool = False

    def __post_init__(self) -> None:
        width, height = self.size
        if width <= 0 or height <= 0:
            raise ValueError(f"depiction size must be positive, got {self.size!r}")
        if self.palette not in PALETTES:
            raise ValueError(
                f"unknown palette {self.palette!r}; available: {sorted(PALETTES)}"
            )
        for index, _note in self.atom_notes:
            if index < 0:
                raise ValueError(f"atom_notes index must be >= 0, got {index}")

    def highlight_colours(self) -> tuple[tuple[float, float, float], ...]:
        """Return the palette as RDKit ``(r, g, b)`` tuples in 0..1."""
        return tuple(_hex_to_rgb(colour) for colour in PALETTES[self.palette])

    def to_key_dict(self) -> dict[str, Any]:
        """A JSON-serialisable, order-stable description (for cache keys)."""
        return {
            "size": list(self.size),
            "highlight_atoms": sorted(self.highlight_atoms),
            "highlight_bonds": sorted(self.highlight_bonds),
            "palette": self.palette,
            "atom_notes": [[index, note] for index, note in sorted(self.atom_notes)],
            "legend": bool(self.legend),
        }


def _hex_to_rgb(colour: str) -> tuple[float, float, float]:
    text = colour.lstrip("#")
    if len(text) != 6:
        raise ValueError(f"colour must be #rrggbb, got {colour!r}")
    return (
        int(text[0:2], 16) / 255.0,
        int(text[2:4], 16) / 255.0,
        int(text[4:6], 16) / 255.0,
    )


def highlight_for_smarts(mol, smarts: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the ``(atom_ids, bond_ids)`` matching *smarts* in *mol*.

    Used by the UI to turn a substructure hit into a :class:`DepictionSpec`
    highlight. Returns empty tuples when nothing matches or the SMARTS is
    invalid — a depiction never fails because a pattern is bad.
    """
    from rdkit import Chem

    if mol is None or not smarts:
        return (), ()
    try:
        query = Chem.MolFromSmarts(smarts)
        if query is None:
            return (), ()
        match = mol.GetSubstructMatch(query)
    except Exception:  # noqa: BLE001 — a bad pattern must never break rendering
        return (), ()
    if not match:
        return (), ()
    atoms = tuple(int(i) for i in match)
    bonds = set()
    for atom_index in atoms:
        for bond in mol.GetAtomWithIdx(atom_index).GetBonds():
            other = bond.GetOtherAtomIdx(atom_index)
            if other in atoms:
                bonds.add(int(bond.GetIdx()))
    return atoms, tuple(sorted(bonds))


# ---------------------------------------------------------------------------
# Preparation and drawer configuration
# ---------------------------------------------------------------------------
def _empty_svg(size: tuple[int, int] = (200, 200)) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{size[0]}" height="{size[1]}" viewBox="0 0 {size[0]} {size[1]}"></svg>'
    )


def _empty_png(cell: tuple[int, int] = (200, 200), n_per_row: int = 1) -> bytes:
    from rdkit.Chem.Draw import rdMolDraw2D

    drawer = rdMolDraw2D.MolDraw2DCairo(n_per_row * cell[0], cell[1], cell[0], cell[1])
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def prepare_mol(mol, *, add_coords: bool = True):
    """Return a drawing-ready copy: 2D coordinates, no explicit Hs, wedged.

    ``AllChem.Compute2DCoords`` is deterministic for a given molecule, so the
    same SMILES always yields the same layout (I11).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    if mol is None:
        return None
    prepared = Chem.Mol(mol)
    if add_coords and prepared.GetNumConformers() == 0:
        AllChem.Compute2DCoords(prepared)
    Chem.WedgeMolBonds(prepared, prepared.GetConformer())
    return prepared


def _configure_drawer(drawer, spec: DepictionSpec) -> None:
    opts = drawer.drawOptions()
    opts.padding = 0.08
    opts.clearBackground = True
    colours = spec.highlight_colours()
    if colours:
        opts.setHighlightColour(colours[0])
    opts.highlightRadius = 0.45
    opts.fillHighlights = True
    for index, note in spec.atom_notes:
        opts.atomLabels[index] = note


def _highlight_args(mol, spec: DepictionSpec):
    """Clamp highlight indices to the molecule and build RDKit colour maps."""
    atoms = sorted({i for i in spec.highlight_atoms if 0 <= i < mol.GetNumAtoms()})
    bonds = sorted({i for i in spec.highlight_bonds if 0 <= i < mol.GetNumBonds()})
    palette = spec.highlight_colours()
    atom_colours = {i: palette[pos % len(palette)] for pos, i in enumerate(atoms)}
    bond_colours = {i: palette[pos % len(palette)] for pos, i in enumerate(bonds)}
    return atoms, bonds, atom_colours, bond_colours


def render_spec_svg(mol, spec: DepictionSpec | None = None) -> str:
    """Render *mol* to an SVG string under *spec* (deterministic, I11)."""
    from rdkit.Chem.Draw import rdMolDraw2D

    spec = spec or DepictionSpec()
    prepared = prepare_mol(mol)
    if prepared is None:
        return _empty_svg(spec.size)
    width, height = spec.size
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    _configure_drawer(drawer, spec)
    atoms, bonds, atom_colours, bond_colours = _highlight_args(prepared, spec)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        prepared,
        highlightAtoms=atoms,
        highlightBonds=bonds,
        highlightAtomColors=atom_colours,
        highlightBondColors=bond_colours,
        legend="" if not spec.legend else None,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def render_spec_png(mol, spec: DepictionSpec | None = None) -> bytes:
    """Render *mol* to PNG bytes under *spec*."""
    from rdkit.Chem.Draw import rdMolDraw2D

    spec = spec or DepictionSpec()
    prepared = prepare_mol(mol)
    if prepared is None:
        return _empty_png(spec.size)
    width, height = spec.size
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    _configure_drawer(drawer, spec)
    atoms, bonds, atom_colours, bond_colours = _highlight_args(prepared, spec)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        prepared,
        highlightAtoms=atoms,
        highlightBonds=bonds,
        highlightAtomColors=atom_colours,
        highlightBondColors=bond_colours,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def render_svg(mol, size: tuple[int, int] = (300, 300)) -> str:
    """Render a single RDKit Mol to an SVG string (legacy signature)."""
    return render_spec_svg(mol, DepictionSpec(size=size))


def render_png_bytes(mol, size: tuple[int, int] = (300, 300)) -> bytes:
    """Render a single RDKit Mol to PNG bytes (legacy signature)."""
    return render_spec_png(mol, DepictionSpec(size=size))


def render_grid_svg(
    mols: list,
    n_per_row: int = 4,
    cell: tuple[int, int] = (200, 200),
) -> str:
    """Render a grid of molecules to a single SVG string."""
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    valid = [m for m in mols if m is not None]
    if not valid:
        return _empty_svg()
    n_rows = (len(valid) + n_per_row - 1) // n_per_row
    drawer = rdMolDraw2D.MolDraw2DSVG(n_per_row * cell[0], n_rows * cell[1], cell[0], cell[1])
    drawer.DrawMolecules([Chem.Mol(m) for m in valid])
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def render_grid_png_bytes(
    mols: list,
    n_per_row: int = 4,
    cell: tuple[int, int] = (200, 200),
) -> bytes:
    """Render a grid of molecules to PNG bytes."""
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    valid = [m for m in mols if m is not None]
    if not valid:
        return _empty_png(cell, n_per_row)
    n_rows = (len(valid) + n_per_row - 1) // n_per_row
    drawer = rdMolDraw2D.MolDraw2DCairo(n_per_row * cell[0], n_rows * cell[1], cell[0], cell[1])
    drawer.DrawMolecules([Chem.Mol(m) for m in valid])
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def write_svg(
    dataset: Dataset,
    path: str | Path,
    grid: bool = True,
    n_per_row: int = 4,
) -> int:
    """Write the dataset's molecules to an SVG file.

    Returns the number of molecules rendered.
    """
    path = Path(path)
    if grid:
        text = render_grid_svg(dataset.mols, n_per_row=n_per_row)
    else:
        text = render_svg(dataset.mols[0]) if dataset.mols else _empty_svg()
    path.write_text(text, encoding="utf-8")
    return len([m for m in dataset.mols if m is not None])


def write_png(
    dataset: Dataset,
    path: str | Path,
    grid: bool = True,
    n_per_row: int = 4,
) -> int:
    """Write the dataset's molecules to a PNG file.

    Returns the number of molecules rendered.
    """
    path = Path(path)
    if grid:
        data = render_grid_png_bytes(dataset.mols, n_per_row=n_per_row)
    else:
        data = render_png_bytes(dataset.mols[0]) if dataset.mols else _empty_png((300, 300))
    path.write_bytes(data)
    return len([m for m in dataset.mols if m is not None])
