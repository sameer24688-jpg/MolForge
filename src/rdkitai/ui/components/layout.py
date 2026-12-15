"""Shared layout pieces for the MolForge workbench pages.

Every page builds its cards, stat rows, molecule images, compound detail view
and download buttons from here, so the three pages look like one product.
"""

from __future__ import annotations

import base64
import html
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from rdkit import Chem

from rdkitai.engine.io_render import render_png_bytes
from rdkitai.ui.services.dataset_service import format_value
from rdkitai.ui.theme import (
    BRAND_CREDIT,
    BRAND_PRODUCT,
    BRAND_TAGLINE,
)

ASSETS = Path(__file__).resolve().parents[2] / "assets"

DOWNLOAD_ICON = ":material/download:"

# (downloads key, button label, file name, MIME type, tooltip)
_DOWNLOADS: tuple[tuple[str, str, str, str, str], ...] = (
    ("sdf", "Download SDF", "molforge_results.sdf", "chemical/x-mdl-sdfile",
     "Structures with 2D coordinates plus properties as SDF data fields."),
    ("csv", "Download CSV", "molforge_results.csv", "text/csv",
     "Every result column, one row per compound."),
    ("report_csv", "Download report (CSV)", "molforge_report.csv", "text/csv",
     "Per-step run report as CSV."),
    ("report_json", "Download report (JSON)", "molforge_report.json",
     "application/json", "Per-step run report as JSON."),
)


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def asset_path(name: str) -> Path | None:
    """Path of a bundled asset, or ``None`` when it is not shipped."""
    path = ASSETS / name
    return path if path.is_file() else None


def page_header(title: str, note: str = "") -> None:
    """Slim title bar: page name and note on the left, tagline on the right."""
    note_html = f'<div class="cmd-note">{html.escape(note)}</div>' if note else ""
    html_block(
        '<div class="cmd-topbar">'
        f'<div><div class="cmd-title">{html.escape(title)}</div>{note_html}</div>'
        f'<div class="cmd-tagline">{html.escape(BRAND_TAGLINE)}</div>'
        "</div>"
    )


def footer() -> None:
    """Single-line footer at the end of the page."""
    html_block(
        '<div class="cmd-footer">'
        f"<b>{html.escape(BRAND_PRODUCT)}</b> · {html.escape(BRAND_CREDIT)}"
        "</div>"
    )


@contextmanager
def card(key: str, title: str | None = None, hint: str | None = None) -> Iterator[None]:
    """A bordered panel that really contains the widgets created inside it.

    ``key`` must be unique on the page; it becomes the ``st-key-card_<key>``
    CSS class the theme styles.
    """
    with st.container(border=True, key=f"card_{key}"):
        if title:
            hint_html = f"<span>{html.escape(hint)}</span>" if hint else ""
            html_block(
                f'<div class="cmd-card-title">{html.escape(title)}{hint_html}</div>'
            )
        yield


def stats(cards: list[tuple[Any, str]]) -> None:
    inner = "".join(
        f'<div class="cmd-stat"><div class="v">{html.escape(str(value))}</div>'
        f'<div class="l">{html.escape(label)}</div></div>'
        for value, label in cards
    )
    html_block(f'<div class="cmd-stats">{inner}</div>')


def mol_image(
    smiles: str, size: tuple[int, int] = (420, 300), alt: str = "structure"
) -> str | None:
    """``<img>`` markup for a structure, or ``None`` when it cannot be drawn."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    png = render_png_bytes(mol, size)
    if not png:
        return None
    data = base64.b64encode(png).decode("ascii")
    return (
        f'<img alt="{html.escape(alt, quote=True)}" '
        f'src="data:image/png;base64,{data}"/>'
    )


def property_cards(row: pd.Series, skip: set[str]) -> str:
    """Markup for one compound's properties as a grid of small cards."""
    cards = [
        f'<div class="cmd-prop"><div class="k">{html.escape(str(col))}</div>'
        f'<div class="x">{html.escape(format_value(value))}</div></div>'
        for col, value in row.items()
        if col not in skip and not str(col).startswith("_rdkitai_")
    ]
    if not cards:
        return '<p class="cmd-muted">No calculated properties yet.</p>'
    return f'<div class="cmd-props">{"".join(cards)}</div>'


ROW_PICKER_LIMIT = 2000
GRID_PAGE_SIZE = 24
GRID_COLUMNS = 4
STRUCTURE_MODES = ("One row", "Selected rows", "All rows")


def _row_labels(df: pd.DataFrame, id_col: str | None) -> list[str]:
    if id_col is None:
        return [f"Row {i + 1}" for i in range(len(df))]
    return [f"Row {i + 1} · {value}" for i, value in enumerate(df[id_col].tolist())]


def parse_row_numbers(text: str, total_rows: int) -> list[int]:
    """Parse one-based, comma-separated row numbers into unique zero-based indices."""
    tokens = [token for token in re.split(r"[\s,;]+", text.strip()) if token]
    if not tokens:
        return []
    try:
        rows = [int(token) for token in tokens]
    except ValueError as exc:
        raise ValueError("Use whole row numbers separated by commas, for example 1, 4, 8.") from exc
    invalid = [row for row in rows if row < 1 or row > total_rows]
    if invalid:
        raise ValueError(f"Row {invalid[0]} is outside the available range 1–{total_rows}.")
    return list(dict.fromkeys(row - 1 for row in rows))


def compound_detail(
    df: pd.DataFrame, smi_col: str, id_col: str | None, key: str
) -> None:
    """One-row picker with the structure on the left and properties on the right."""
    if len(df) <= ROW_PICKER_LIMIT:
        labels = _row_labels(df, id_col)
        idx = int(st.selectbox(
            "Row", options=list(range(len(df))),
            format_func=lambda i: labels[i], key=key,
        ))
    else:
        # Sending a million labels to the browser on every rerun is not viable.
        row_number = int(st.number_input(
            "Row number", min_value=1, max_value=len(df), value=1, key=key,
            help="Large library: enter a one-based row number instead of using a dropdown.",
        ))
        idx = row_number - 1
    row = df.iloc[idx]
    smiles = str(row[smi_col])
    label = f"Row {idx + 1}"
    if id_col is not None:
        label += f" · {row[id_col]}"
    left, right = st.columns([1, 1.25])
    with left, card(f"{key}_structure", "Structure"):
        image = mol_image(smiles, alt=f"Structure for {label}")
        html_block(
            f'<div class="cmd-mol">{image}</div>' if image
            else '<p class="cmd-muted">This structure could not be drawn.</p>'
        )
        html_block(f'<div class="cmd-smiles">{html.escape(smiles)}</div>')
    with right, card(f"{key}_properties", "Properties"):
        html_block(property_cards(row, {smi_col}))


def structure_grid(
    df: pd.DataFrame,
    smi_col: str,
    id_col: str | None,
    indices: Sequence[int],
    key: str,
) -> None:
    """Paginated structure cards for a selected sequence of row indices."""
    pages = max(1, (len(indices) + GRID_PAGE_SIZE - 1) // GRID_PAGE_SIZE)
    page = 1
    if pages > 1:
        page = st.pagination(pages, key=f"{key}_page")
    start = (page - 1) * GRID_PAGE_SIZE
    visible = indices[start:start + GRID_PAGE_SIZE]
    st.caption(f"Showing {len(visible)} of {len(indices)} structures.")
    labels = _row_labels(df, id_col) if len(df) <= ROW_PICKER_LIMIT else None
    for offset in range(0, len(visible), GRID_COLUMNS):
        columns = st.columns(GRID_COLUMNS)
        for column, idx in zip(columns, visible[offset:offset + GRID_COLUMNS], strict=False):
            label = labels[idx] if labels is not None else f"Row {idx + 1}"
            row = df.iloc[idx]
            image = mol_image(str(row[smi_col]), (300, 220), alt=f"Structure for {label}") or (
                '<p class="cmd-muted">Could not be drawn</p>'
            )
            with column:
                html_block(
                    f'<div class="cmd-mol-card">{image}'
                    f'<div class="n">{html.escape(label)}</div></div>'
                )


def structure_browser(
    df: pd.DataFrame, smi_col: str, id_col: str | None, key: str
) -> None:
    """Post-run structure viewer: one row, multiple selected rows, or all rows."""
    mode = st.selectbox("Show structures", STRUCTURE_MODES, key=f"{key}_mode")
    if mode == "One row":
        compound_detail(df, smi_col, id_col, key=f"{key}_row")
        return
    if mode == "All rows":
        structure_grid(df, smi_col, id_col, range(len(df)), key=f"{key}_all")
        return

    if len(df) <= ROW_PICKER_LIMIT:
        labels = _row_labels(df, id_col)
        selected = st.multiselect(
            "Rows", options=list(range(len(df))),
            format_func=lambda i: labels[i], key=f"{key}_rows",
            placeholder="Choose one or more rows",
        )
    else:
        text = st.text_input(
            "Row numbers", key=f"{key}_rows", placeholder="1, 4, 8",
            help="Large library: enter one-based row numbers separated by commas.",
        )
        try:
            selected = parse_row_numbers(text, len(df))
        except ValueError as exc:
            st.error(str(exc))
            return
    if not selected:
        st.info("Select at least one row to display its structures.")
        return
    structure_grid(df, smi_col, id_col, selected, key=f"{key}_selected")


def download_panel(
    downloads: dict[str, bytes | Callable[[], bytes]],
    n_rows: int,
    *,
    key: str = "results",
    title: str = "Download results",
) -> None:
    """Result and run-report downloads; callable data is generated on demand."""
    with card(f"downloads_{key}", title, f"{n_rows} rows"):
        for column, (download_key, label, file_name, mime, tip) in zip(
            st.columns(len(_DOWNLOADS)), _DOWNLOADS, strict=True
        ):
            with column:
                if download_key in downloads:
                    st.download_button(
                        label, data=downloads[download_key], file_name=file_name, mime=mime,
                        type="primary" if download_key == "sdf" else "secondary",
                        icon=DOWNLOAD_ICON, width="stretch", help=tip,
                        key=f"{key}_download_{download_key}",
                        on_click="ignore",
                    )
                else:
                    st.button(
                        label, disabled=True, width="stretch",
                        key=f"{key}_download_unavailable_{download_key}",
                        help="Not available for this result set.",
                    )
        st.caption(
            "SDF opens in ChemDraw, PyMOL and DataWarrior. CSV holds one row per "
            "compound. The run report lists every executed operation with its "
            "row counts, status and any error. Files are generated when downloaded."
        )
