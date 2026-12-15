"""Result bundle — SDF + two CSVs + an HTML contact sheet (P4.6).

The bundle is the shareable artefact of a session:

- ``results.sdf`` — molecules with 2D coordinates, wedged stereo, and every
  property field (``engine.io_molecular.write_sdf``);
- ``results.csv`` — the short, readable results table (see
  :mod:`rdkitai.project.export_profiles`);
- ``results_full.csv`` — the same rows with the ``_rdkitai_*`` audit columns
  kept, so any number in the short table can be reproduced;
- ``results.html`` — a contact sheet with a depiction, selected properties, and
  an optional highlight overlay per molecule.

XLSX-with-images and base64-in-CSV stay **advanced, off by default**: they bloat
files and are an easy way to leak structures into places that do not expect them.
"""

from __future__ import annotations

import base64
import html
from dataclasses import dataclass, field
from pathlib import Path

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_molecular import write_sdf
from rdkitai.engine.io_render import DepictionSpec, render_spec_png
from rdkitai.engine.io_tabular import write_csv

#: Properties shown in the contact sheet when present, in display order.
DEFAULT_PROPERTIES: tuple[str, ...] = (
    "MW",
    "LogP",
    "TPSA",
    "HBD",
    "HBA",
    "QED",
    "SA_Score",
    "LogD_pH7.4",
    "CNS_MPO",
    "BBB_Score",
    "ChemClass",
    "Compound_Grade",
    "Formula",
)


@dataclass
class BundleResult:
    """Paths written by :func:`export_bundle`, and what was left out.

    ``csv`` is the short results table; ``csv_audit`` is the same rows with the
    engine's ``_rdkitai_*`` audit columns kept. ``n_skipped`` counts rows that
    could not be written to the SDF (an unparseable structure). They are
    reported, never dropped silently (B15).
    """

    sdf: Path
    csv: Path
    html: Path | None = None
    n_rows: int = 0
    n_skipped: int = 0
    stale_columns: tuple[str, ...] = ()
    csv_audit: Path | None = None

    @property
    def complete(self) -> bool:
        return self.n_skipped == 0

    @property
    def has_stale(self) -> bool:
        return bool(self.stale_columns)


@dataclass
class ContactSheetOptions:
    """Rendering options for the HTML contact sheet."""

    properties: tuple[str, ...] = DEFAULT_PROPERTIES
    size: int = 150
    highlight_smarts: str = ""
    max_rows: int = 500
    title: str = "MolForge result bundle"
    notes: dict[str, str] = field(default_factory=dict)


def _img_tag(png: bytes) -> str:
    encoded = base64.b64encode(png).decode("ascii")
    return f'<img alt="structure" src="data:image/png;base64,{encoded}" />'


def _highlight_ids(mol, smarts: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not smarts:
        return (), ()
    from rdkitai.engine.io_render import highlight_for_smarts

    return highlight_for_smarts(mol, smarts)


def contact_sheet_html(dataset: Dataset, options: ContactSheetOptions | None = None) -> str:
    """Render the dataset as a standalone HTML contact sheet.

    One card per molecule: depiction, the requested properties that exist, and
    any per-row note. Highlight overlays come from ``highlight_smarts`` when set.
    """
    options = options or ContactSheetOptions()
    present = [name for name in options.properties if name in dataset.columns]
    has_name = "Name" in dataset.columns

    cards: list[str] = []
    limit = min(len(dataset), options.max_rows)
    # Stream the rows: the sheet is capped, so an out-of-core library is never
    # materialised just to render a preview (P6.3).
    projection = [*present, *(["Name"] if has_name else [])]
    for row, record in enumerate(dataset.iter_rows(projection, limit=limit)):
        mol = dataset.mol_at(row)
        atoms, bonds = _highlight_ids(mol, options.highlight_smarts)
        spec = DepictionSpec(
            size=(options.size, options.size),
            highlight_atoms=atoms,
            highlight_bonds=bonds,
        )
        png = render_spec_png(mol, spec)
        smiles = str(dataset.row(row).get(dataset.smiles_col, ""))
        fields = "".join(
            f"<div class='prop'><span>{html.escape(str(name))}</span>"
            f"<b>{html.escape(str(record.get(name)))}</b></div>"
            for name in present
        )
        note = options.notes.get(smiles, "")
        note_html = f"<p class='note'>{html.escape(note)}</p>" if note else ""
        name = str(record.get("Name") or "") if has_name else ""
        name_html = f"<div class='name'>{html.escape(name)}</div>" if name else ""
        cards.append(
            "<div class='card'>"
            f"{_img_tag(png)}"
            f"{name_html}"
            f"<code>{html.escape(smiles)}</code>"
            f"{fields}{note_html}"
            "</div>"
        )

    truncated = (
        f"<p class='note'>Showing the first {options.max_rows} of {len(dataset)} rows.</p>"
        if len(dataset) > options.max_rows
        else ""
    )
    stale = dataset.stale_columns()
    warning = (
        "<p class='warning'>⚠ Stale derived columns (molecules changed after they "
        f"were computed): {html.escape(', '.join(stale))}</p>"
        if stale
        else ""
    )
    return _page(options.title, warning + "".join(cards), truncated)


def _page(title: str, body: str, footer: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; color: #1d1d1f; }}
  h1 {{ font-size: 20px; }}
  .grid {{ display: grid; gap: 12px; }}
  .grid {{ grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); }}
  .card {{ border: 1px solid #ddd; border-radius: 8px; padding: 8px; background: #fff; }}
  .card img {{ display: block; margin: 0 auto 6px; }}
  .card code {{ display: block; font-size: 11px; color: #555; }}
  .card code {{ word-break: break-all; margin-bottom: 4px; }}
  .card .name {{ font-size: 13px; font-weight: 600; margin-bottom: 2px; }}
  .prop {{ display: flex; justify-content: space-between; font-size: 12px; }}
  .prop span {{ color: #777; }}
  .note {{ font-size: 12px; color: #8a6d00; }}
  .warning {{ font-size: 13px; color: #8a1f11; background: #fff4e5;
              padding: 8px 12px; border-radius: 6px; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<div class="grid">{body}</div>
{footer}
</body>
</html>
"""


def export_bundle(
    dataset: Dataset,
    directory: str | Path,
    *,
    stem: str = "results",
    with_html: bool = True,
    with_audit: bool = True,
    options: ContactSheetOptions | None = None,
) -> BundleResult:
    """Write ``results.sdf``, ``results.csv``, ``results_full.csv``, ``results.html``.

    ``results.csv`` is the short, readable results table; ``results_full.csv``
    keeps the ``_rdkitai_*`` audit columns so a number can be reproduced. Pass
    *with_audit* false to write the short table only.
    """
    from rdkitai.project.export_profiles import profile_columns

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    sdf_path = target / f"{stem}.sdf"
    csv_path = target / f"{stem}.csv"

    n_written = write_sdf(dataset, sdf_path)
    write_csv(dataset, csv_path, columns=profile_columns(dataset.columns, "short"))
    audit_path: Path | None = None
    if with_audit:
        audit_path = target / f"{stem}_full.csv"
        write_csv(dataset, audit_path, columns=profile_columns(dataset.columns, "audit"))

    html_path: Path | None = None
    if with_html:
        html_path = target / f"{stem}.html"
        html_path.write_text(contact_sheet_html(dataset, options), encoding="utf-8")

    # write_sdf skips rows whose structure cannot be parsed; say so (B15).
    n_skipped = max(0, len(dataset) - n_written)
    return BundleResult(
        sdf=sdf_path,
        csv=csv_path,
        html=html_path,
        n_rows=n_written,
        n_skipped=n_skipped,
        stale_columns=tuple(dataset.stale_columns()),
        csv_audit=audit_path,
    )
