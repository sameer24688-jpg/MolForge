"""Pipeline & Export — run history, result downloads and a replayable script."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from rdkitai.ui.components.layout import DOWNLOAD_ICON, card, download_panel, stats
from rdkitai.ui.services.dataset_service import deferred_downloads
from rdkitai.ui.state import get_result, get_source_label

RESULT_CSV = "molforge_results.csv"


def show() -> None:
    result = get_result()
    if result is None:
        st.info("Run calculations on the **Setup & Run** page first.")
        return

    report: list[dict[str, Any]] = result.get("report", [])
    if report:
        n_removed = sum(int(r.get("n_removed", 0) or 0) for r in report)
        n_failures = sum(int(r.get("n_failures", 0) or 0) for r in report)
        n_errors = sum(1 for r in report if r.get("status") != "ok")
        stats([
            (len(report), "Steps"),
            (report[0]["rows_before"], "Rows in"),
            (report[-1]["rows_after"], "Rows out"),
            (n_errors, "Steps with errors"),
        ])

        with card("history", "Pipeline history", f"{len(report)} steps"):
            st.dataframe(
                pd.DataFrame(report), hide_index=True, width="stretch",
                alt="Executed pipeline steps, row counts and status",
            )
            st.caption(
                f"Rows removed by filters: {n_removed} · "
                f"parse/step failures recorded: {n_failures}"
            )
    else:
        st.info("No operations were selected; the parsed library is still available to export.")

    if result.get("parse_failures"):
        with card("failures", "Parse failures"):
            st.dataframe(
                pd.DataFrame([{"Detail": str(f)} for f in result["parse_failures"]]),
                hide_index=True, width="stretch", alt="Input rows that could not be parsed",
            )

    download_panel(
        deferred_downloads(result), int(result.get("n_rows", len(result["df"]))),
        key="pipeline", title="Pipeline & Export downloads",
    )

    with card("repro", "Reproducibility", "Replay this run without the workbench"):
        try:
            script = pipeline_script(result["dataset"], get_source_label())
        except Exception as exc:
            st.warning(f"This run cannot be exported as a standalone script: {exc}")
        else:
            st.download_button(
                "Download pipeline.py", data=script.encode("utf-8"),
                file_name="pipeline.py", mime="text/x-python", icon=DOWNLOAD_ICON,
                help="Standalone Python script that replays every recorded operation.",
            )
            st.caption(
                f"Usage: python pipeline.py <input> <output.csv> "
                f"(defaults: {_script_input(get_source_label())}, {RESULT_CSV})."
            )


def _script_input(source_label: str) -> str:
    """Default input file name written into the script."""
    return source_label if Path(source_label).suffix else "input.smi"


def pipeline_script(dataset: Any, source_label: str = "") -> str:
    """Source of a standalone ``pipeline.py`` that replays the dataset history."""
    from rdkitai.project.script_export import export_pipeline

    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / RESULT_CSV
        path = export_pipeline(dataset, output, input_path=_script_input(source_label))
        text = path.read_text(encoding="utf-8")
    # The exporter embeds the temporary output path; point it at a plain file name.
    return text.replace(repr(str(output)), repr(RESULT_CSV))
