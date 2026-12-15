"""Explore — one-row detail, selected structures, or the complete result grid."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from rdkitai.ui.components.layout import card, structure_browser
from rdkitai.ui.services.dataset_service import id_column, smiles_column
from rdkitai.ui.state import get_result, get_run_id


def show() -> None:
    result = get_result()
    if result is None:
        st.info("Run calculations on the **Setup & Run** page first.")
        return

    df: pd.DataFrame = result["df"]
    smi_col = smiles_column(df)
    id_col = id_column(df)
    if smi_col is None or df.empty:
        st.info("No structures to show.")
        return

    total = int(result.get("n_rows", len(df)))
    if result.get("preview_truncated"):
        st.warning(
            f"Large result: the viewer uses the first {len(df):,} of {total:,} rows. "
            "Use the Pipeline & Export page for the complete CSV/SDF.",
            title="Bounded result preview",
            icon=":material/visibility:",
        )
    with card("structures", "Structures", f"{total:,} compounds"):
        structure_browser(df, smi_col, id_col, key=f"explore_structures_{get_run_id()}")
