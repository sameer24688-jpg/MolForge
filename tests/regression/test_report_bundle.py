"""P4.6 — result bundle: SDF with 2D coords + properties, CSV, HTML sheet."""

from __future__ import annotations

import pandas as pd

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_molecular import write_sdf
from rdkitai.project.report_export import (
    ContactSheetOptions,
    contact_sheet_html,
    export_bundle,
)

#: 500 rows built from a handful of molecules (fast, still exercises the bundle).
SMILES = ["CCO", "c1ccccc1", "CC(=O)O", "c1ccncc1", "COc1ccccc1"]
#: A stereo fixture: (S)-alanine must keep its R/S assignment through a round-trip.
STEREO_SMILES = "C[C@@H](N)C(=O)O"


def _dataset(n: int = 500) -> Dataset:
    rows = [SMILES[i % len(SMILES)] for i in range(n)]
    return Dataset(
        pd.DataFrame(
            {
                "SMILES": rows,
                "MW": [46.07 + (i % 7) for i in range(n)],
                "LogP": [(-0.5 + 0.1 * (i % 5)) for i in range(n)],
                "QED": [0.4 + 0.01 * (i % 9) for i in range(n)],
            }
        )
    )


def test_bundle_writes_three_files(tmp_path):
    """Exit: bundle export on a 500-row fixture produces three files."""
    result = export_bundle(_dataset(500), tmp_path)
    assert result.sdf.exists()
    assert result.csv.exists()
    assert result.html is not None and result.html.exists()
    assert result.n_rows == 500


def _reopen_sdf(path):
    """Parse an SDF with RDKit directly (the Dataset stores SMILES, by design D5)."""
    from rdkit import Chem

    return [m for m in Chem.SDMolSupplier(str(path), removeHs=False) if m is not None]


def test_sdf_reopens_with_conformers_and_properties(tmp_path):
    """Exit: the SDF reopens in RDKit with conformers present and property fields."""
    result = export_bundle(_dataset(10), tmp_path, with_html=False)
    mols = _reopen_sdf(result.sdf)
    assert len(mols) == 10
    for mol in mols:
        assert mol.GetNumConformers() == 1  # defect 23: never a blank grid
        assert mol.HasProp("MW")
        assert mol.HasProp("LogP")
        assert mol.HasProp("SMILES")


def test_sdf_properties_carry_the_values(tmp_path):
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"], "MW": [46.07], "Note": ["hello"]}))
    out = tmp_path / "one.sdf"
    assert write_sdf(ds, out) == 1
    mol = _reopen_sdf(out)[0]
    assert mol.GetProp("MW") == "46.07"
    assert mol.GetProp("Note") == "hello"


def test_stereo_survives_the_round_trip(tmp_path):
    """Exit: a stereo fixture preserves R/S after round-trip."""
    from rdkit import Chem

    ds = Dataset(pd.DataFrame({"SMILES": [STEREO_SMILES]}))
    out = tmp_path / "stereo.sdf"
    write_sdf(ds, out)
    mol = _reopen_sdf(out)[0]
    assert Chem.MolToSmiles(mol, isomericSmiles=True) == Chem.MolToSmiles(
        Chem.MolFromSmiles(STEREO_SMILES), isomericSmiles=True
    )


def test_html_renders_in_a_headless_check(tmp_path):
    """Exit: the HTML contact sheet is well-formed and embeds depictions."""
    result = export_bundle(_dataset(5), tmp_path)
    text = result.html.read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>")
    assert text.rstrip().endswith("</html>")
    assert "data:image/png;base64," in text
    assert "MW" in text
    assert text.count("class='card'") == 5 or text.count('class="card"') == 5


def test_html_highlight_overlay_and_cap():
    ds = _dataset(20)
    html_text = contact_sheet_html(
        ds, ContactSheetOptions(highlight_smarts="c1ccccc1", max_rows=5)
    )
    assert html_text.count("<div class='card'>") == 5
    assert "Showing the first 5 of 20 rows." in html_text


def test_bundle_without_html(tmp_path):
    result = export_bundle(_dataset(3), tmp_path, with_html=False)
    assert result.html is None
    assert not (tmp_path / "results.html").exists()
