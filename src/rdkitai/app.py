"""MolForge Streamlit workbench — cheminformatics without the coding.

Every calculation property is driven by an on/off switch. Switches are only
applied when you press **Run calculations**, so the result always matches the
settings shown in the sidebar. All chemistry runs through the existing
``rdkitai.engine`` operation registry; nothing is re-implemented here.

Start it with either::

    rdkitai gui
    streamlit run src/rdkitai/app.py
"""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from rdkitai.core.config import get_config
from rdkitai.engine import REGISTRY
from rdkitai.engine.catalog import (
    KIND_BOOL,
    KIND_ENUM,
    KIND_FLOAT,
    KIND_FLOAT_LIST,
    KIND_INT,
    KIND_STR_LIST,
    OpParam,
    build_params,
    op_available,
    op_params,
    op_summary,
    ops_by_category,
)
from rdkitai.engine.io_molecular import RowLimitExceededError
from rdkitai.ui.components.layout import (
    ASSETS,
    asset_path,
    card,
    download_panel,
    footer,
    html_block,
    page_header,
    stats,
    structure_browser,
)
from rdkitai.ui.components.run_timer import format_elapsed, running_timer_html
from rdkitai.ui.services.dataset_service import (
    GRAPH_SAMPLE_ROWS,
    SWITCH_GROUPS,
    TABLE_PREVIEW_ROWS,
    deferred_downloads,
    load_path,
)
from rdkitai.ui.services.dataset_service import (
    build_downloads as _build_downloads,
)
from rdkitai.ui.services.dataset_service import (
    id_column as _id_column,
)
from rdkitai.ui.services.dataset_service import (
    load_input as _load_input,
)
from rdkitai.ui.services.dataset_service import (
    run_calculations as _run_calculations,
)
from rdkitai.ui.services.dataset_service import (
    smiles_column as _smiles_column,
)
from rdkitai.ui.state import (
    ALLOW_LARGE_INPUTS_KEY,
    allow_large_inputs,
    clear_adv_queue,
    get_adv_queue,
    get_result,
    get_run_id,
    get_source_label,
    set_result,
    set_source_label,
    switch_key,
    switch_value,
)
from rdkitai.ui.theme import BRAND_PRODUCT, CSS, TEAL

# --- re-exported for backward compat -----------------------------------------
build_downloads = _build_downloads
load_input = _load_input
run_calculations = _run_calculations
_ASSETS = ASSETS

EXPORT_PAGE_KEY = "_ui_export_page"

PAGE_NOTES = {
    "Setup & Run": "Load a library, choose what to calculate, then run.",
    "Explore": "Browse the structures and inspect one compound at a time.",
    "Pipeline & Export": "Review every executed step and export the results.",
}


# ═══════════════════════════════════════════════════════════════════════════════
# ENGINE HELPERS (sidebar uses these)
# ═══════════════════════════════════════════════════════════════════════════════
def _switch_state_key(key: str) -> str:
    return switch_key(key)


def _is_on(sw: dict[str, Any]) -> bool:
    return switch_value(sw["key"], sw["default"])


def _enabled_steps(ph: float) -> list[tuple[str, str, dict[str, Any]]]:
    steps: list[tuple[str, str, dict[str, Any]]] = []
    for group in SWITCH_GROUPS.values():
        for sw in group["switches"]:
            if not _is_on(sw):
                continue
            params: dict[str, Any] = {}
            if sw.get("params") == "logd_ph":
                params = {"pH": [float(ph)]}
            steps.append((sw["label"], sw["op"], params))
    return steps


ADV_QUEUE_KEY = "adv_queue"


def _adv_queue() -> list[dict[str, Any]]:
    return get_adv_queue()


def _queued_steps() -> list[tuple[str, str, dict[str, Any]]]:
    return [(item["op"], item["op"], item["params"]) for item in _adv_queue()]


def _render_param_input(op_name: str, spec: OpParam) -> Any:
    key = f"advp_{op_name}_{spec.name}"
    label = spec.name + (f" ({spec.unit})" if spec.unit else "")
    help_text = spec.help or None
    if spec.kind == KIND_BOOL:
        default = bool(spec.default) if spec.has_default else False
        return st.toggle(label, value=default, key=key, help=help_text)
    if spec.kind == KIND_ENUM:
        options = list(spec.enum)
        default = (
            spec.default if spec.has_default and spec.default in options
            else (options[0] if options else "")
        )
        index = options.index(default) if default in options else 0
        return st.selectbox(label, options, index=index, key=key, help=help_text)
    if spec.kind in (KIND_INT, KIND_FLOAT):
        if not spec.has_default:
            hint = (spec.help + " " if spec.help else "") + "(blank = unset)"
            return st.text_input(label, value="", key=key, help=hint)
        is_int = spec.kind == KIND_INT
        kwargs: dict[str, Any] = {
            "key": key, "help": help_text,
            "value": int(spec.default) if is_int else float(spec.default),
            "step": 1 if is_int else 0.1,
        }
        if spec.minimum is not None:
            kwargs["min_value"] = int(spec.minimum) if is_int else float(spec.minimum)
        if spec.maximum is not None:
            kwargs["max_value"] = int(spec.maximum) if is_int else float(spec.maximum)
        return st.number_input(label, **kwargs)
    if spec.kind in (KIND_STR_LIST, KIND_FLOAT_LIST):
        default = spec.default if spec.has_default else []
        text = ", ".join(str(v) for v in default) if isinstance(default, (list, tuple)) else ""
        hint = (spec.help + " " if spec.help else "") + "(comma-separated)"
        return st.text_input(label, value=text, key=key, help=hint)
    default = spec.default if spec.has_default and isinstance(spec.default, str) else ""
    return st.text_input(label, value=default, key=key, help=help_text)


def _render_advanced_ops() -> None:
    with st.container():
        st.markdown("**Advanced operations**")
        st.caption(
            "Every remaining engine operation with its own parameters. Add steps "
            "to the run queue; they run after the switches above."
        )
        choices: list[str] = []
        for category, names in ops_by_category(tier="advanced").items():
            for name in names:
                if op_available(REGISTRY.get(name))[0]:
                    choices.append(f"{category} · {name}")
        if not choices:
            st.info("No advanced operations are runnable from the workbench.")
            return
        selected = st.selectbox("Operation", choices, key="adv_op_choice")
        op_name = selected.split(" · ")[-1]
        op = REGISTRY.get(op_name)
        st.caption(f"{op.category} · {op.tier} · output: {op.output}")
        if op.docstring:
            st.caption(op.docstring)
        values: dict[str, Any] = {}
        current_group = None
        for spec in op_params(op):
            if spec.group and spec.group != current_group:
                current_group = spec.group
                st.markdown(f"**{current_group}**")
            values[spec.name] = _render_param_input(op_name, spec)
        if st.button("Add to run queue", key="adv_add", width="stretch"):
            try:
                params = build_params(op, values)
            except Exception as exc:
                st.error(f"Could not queue {op_name}: {exc}")
            else:
                _adv_queue().append({"op": op_name, "params": params})
                st.success(f"Queued {op_name}")
        queue = _adv_queue()
        if queue:
            st.markdown("**Run queue**")
            for index, item in enumerate(queue):
                col_a, col_b = st.columns([5, 1])
                col_a.markdown(f"`{index + 1}.` **{item['op']}** — `{item['params']}`")
                if col_b.button(
                    ":material/close:", key=f"adv_del_{index}", type="tertiary",
                    help="Remove this step from the queue.",
                ):
                    queue.pop(index)
                    st.rerun()
            if st.button("Clear queue", key="adv_clear", width="stretch"):
                clear_adv_queue()
                st.rerun()


def render_ops_reference() -> None:
    """Collapsed table listing every registered engine operation."""
    with st.expander(
        f"Operation reference ({len(REGISTRY)} operations)",
        expanded=False, icon=":material/menu_book:",
    ):
        rows = []
        for name in sorted(REGISTRY.names()):
            summary = op_summary(name)
            rows.append(
                {
                    "Operation": summary["op"],
                    "Category": summary["category"],
                    "Tier": summary["tier"],
                    "Runnable": "yes" if summary["available"] else "no",
                    "Description": summary["description"],
                    "Note": summary["reason"],
                }
            )
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, width="stretch", height=380,
            alt="All registered operations with category, availability and description",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — one options panel; the library is loaded in the main area
# ═══════════════════════════════════════════════════════════════════════════════
def render_sidebar() -> float:
    """Draw one options panel and return the pH chosen for logD."""
    ph = 7.4
    with st.sidebar.expander("Options", expanded=False, icon=":material/tune:"):
        st.caption("Choose calculations and optional advanced operations for the next run.")
        for group_name, group in SWITCH_GROUPS.items():
            with st.container():
                st.markdown(f"**{group_name}**")
                st.caption(group["help"])
                for sw in group["switches"]:
                    st.toggle(
                        sw["label"], value=sw["default"],
                        key=_switch_state_key(sw["key"]),
                    )
                    if sw.get("params") == "logd_ph" and _is_on(sw):
                        ph = st.number_input(
                            "pH", min_value=0.0, max_value=14.0, value=7.4,
                            step=0.1, key="logd_ph_value",
                        )
        st.divider()
        st.markdown("**Large libraries**")
        row_limit = int(get_config().max_rows)
        st.toggle(
            f"Allow inputs above the {row_limit:,}-row limit",
            value=False, key=ALLOW_LARGE_INPUTS_KEY,
            help="Reads larger SMILES, SDF or CSV files through the out-of-core "
                 "store. On-screen structures, graphs and the table use a bounded "
                 "preview; CSV/SDF downloads contain every row.",
        )
        st.caption(
            "Off by default: files above the limit are rejected to prevent an "
            "accidental multi-million-row run."
        )
        st.divider()
        _render_advanced_ops()
    return float(ph)


# ═══════════════════════════════════════════════════════════════════════════════
# LIBRARY INPUT
# ═══════════════════════════════════════════════════════════════════════════════
def render_library_card(ph: float) -> dict[str, Any]:
    """Library input with the Run button directly beneath it."""
    with card("library", "Library", "Upload a file or paste SMILES"):
        left, right = st.columns(2, gap="large")
        with left:
            upload = st.file_uploader(
                "CSV, SMI, TXT, SDF or CDXML (up to 200 MB)",
                type=["csv", "smi", "txt", "sdf", "cdxml"],
            )
            file_path = st.text_input(
                "…or a file path on this computer (any size)",
                value="", key="library_path",
                placeholder="path/to/screening_library.smi",
                help="Read straight from disk, so there is no size limit. Use this "
                     "for large SMILES, SDF or CSV files.",
            ).strip().strip('"')
            smiles_col = st.text_input("SMILES column (CSV)", value="SMILES")
        with right:
            pasted = st.text_area(
                "…or paste SMILES (one per line)", value="", height=190,
                placeholder="CCO ethanol\nc1ccccc1O phenol",
            )
        has_input = upload is not None or bool(file_path) or bool(pasted.strip())
        # A horizontal row keeps the button at its natural width, so its label
        # is never cut off on a narrow window.
        with st.container(horizontal=True, vertical_alignment="center"):
            run_clicked = st.button(
                "Run calculations", type="primary", disabled=not has_input,
                icon=":material/play_arrow:",
            )
            if has_input:
                n_steps = len(_enabled_steps(ph)) + len(_adv_queue())
                if upload is not None:
                    source = upload.name
                elif file_path:
                    source = Path(file_path).name
                else:
                    source = "pasted SMILES"
                st.caption(
                    f"Ready: {source} · {n_steps} operation(s) selected under Options."
                )
            else:
                st.caption(
                    "Add a CSV, SMI, TXT or CDXML file, or paste SMILES, to enable "
                    "the run. Calculations are chosen under Options in the sidebar."
                )
    return {
        "upload_bytes": upload.getvalue() if upload is not None else None,
        "upload_name": upload.name if upload is not None else None,
        "file_path": file_path,
        "pasted": pasted,
        "smiles_col": smiles_col or "SMILES",
        "ph": float(ph),
        "has_input": has_input,
        "run_clicked": run_clicked,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# RESULT TABS
# ═══════════════════════════════════════════════════════════════════════════════
def render_structure_tab(df: pd.DataFrame, key: str = "structures") -> None:
    smi_col = _smiles_column(df)
    if smi_col is None or df.empty:
        st.info("No structures to show. Run calculations with valid SMILES input.")
        return
    with card(f"structures_{key}", "Structures", f"{len(df)} rows"):
        structure_browser(df, smi_col, _id_column(df), key=key)


# Transparent backgrounds let the charts sit on the white card behind them.
_CHART_LAYOUT: dict[str, Any] = {
    "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
}


def render_graph_tab(df: pd.DataFrame) -> None:
    plot_df = df
    if len(df) > GRAPH_SAMPLE_ROWS:
        plot_df = df.sample(GRAPH_SAMPLE_ROWS, random_state=0)
    numeric = [
        c for c in plot_df.select_dtypes(include="number").columns
        if not c.startswith("_rdkitai_")
    ]
    if not numeric:
        st.info("Turn on at least one numeric calculation to plot it.")
        return
    if len(plot_df) < len(df):
        st.caption(
            f"Graphs sample {len(plot_df):,} of {len(df):,} preview rows for a "
            "responsive plot; the exported CSV/SDF keeps every row."
        )
    c1, c2 = st.columns(2)
    with c1, card("histogram", "Distribution"):
        col = st.selectbox("Property", numeric, key="hist_col")
        fig = px.histogram(
            plot_df, x=col, nbins=30, color_discrete_sequence=[TEAL],
            template="plotly_white",
        )
        fig.update_layout(height=340, **_CHART_LAYOUT)
        st.plotly_chart(fig, width="stretch", alt=f"Distribution of {col}")
    with c2, card("scatter", "Property relationship"):
        if len(numeric) >= 2:
            x_col = st.selectbox("X axis", numeric, index=0, key="sc_x")
            y_col = st.selectbox("Y axis", numeric, index=1, key="sc_y")
            fig2 = px.scatter(plot_df, x=x_col, y=y_col, template="plotly_white")
            fig2.update_traces(marker={"size": 9, "opacity": 0.75, "color": TEAL})
            fig2.update_layout(height=340, **_CHART_LAYOUT)
            st.plotly_chart(
                fig2, width="stretch", alt=f"Relationship between {x_col} and {y_col}"
            )
        else:
            st.info("Scatter needs at least two numeric columns.")


def render_table_tab(
    df: pd.DataFrame, total_rows: int | None = None, truncated: bool = False
) -> None:
    visible = df if len(df) <= TABLE_PREVIEW_ROWS else df.head(TABLE_PREVIEW_ROWS)
    st.dataframe(
        visible, hide_index=True, width="stretch",
        alt="Calculated properties for every result row",
    )
    total = int(total_rows if total_rows is not None else len(df))
    if truncated or total > len(visible):
        st.caption(
            f"Table shows the first {len(visible):,} of {total:,} rows. "
            "Download the CSV/SDF for the complete result set."
        )


def render_report_tab(report: list[dict[str, Any]]) -> None:
    if not report:
        st.caption("Run calculations to populate the report.")
        return
    n_removed = sum(int(row.get("n_removed", 0) or 0) for row in report)
    n_failures = sum(int(row.get("n_failures", 0) or 0) for row in report)
    n_errors = sum(1 for row in report if row.get("status") != "ok")
    stats([
        (len(report), "Steps"), (report[0]["rows_before"], "Rows in"),
        (report[-1]["rows_after"], "Rows out"), (n_errors, "Steps with errors"),
    ])
    st.dataframe(
        pd.DataFrame(report), hide_index=True, width="stretch",
        alt="Per-step calculation report with row counts and status",
    )
    st.caption(
        f"Rows removed by filters: {n_removed} · "
        f"parse/step failures recorded: {n_failures}"
    )


def render_audit_tab(result: dict[str, Any]) -> None:
    with card("run_log", "Run log"):
        if not result["applied"]:
            st.caption("No switches were ON when the calculation ran.")
        chips = [
            f"<span class='cmd-chip ok'>{html.escape(a)}</span>"
            for a in result["applied"]
        ]
        if result["errors"]:
            chips += [
                f"<span class='cmd-chip bad'>{html.escape(e)}</span>"
                for e in result["errors"]
            ]
        else:
            chips.append("<span class='cmd-chip ok'>No operation errors</span>")
        chips += [
            f"<span class='cmd-chip warn'>{html.escape(str(warning))}</span>"
            for warning in result["warnings"]
        ]
        html_block(f"<div class='cmd-chips'>{''.join(chips)}</div>")
    if result["parse_failures"]:
        with card("parse_failures", "Parse failures"):
            st.dataframe(
                pd.DataFrame([{"Detail": str(f)} for f in result["parse_failures"]]),
                hide_index=True, width="stretch",
                alt="Input rows that could not be parsed",
            )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE
# ═══════════════════════════════════════════════════════════════════════════════
def _results_heading(result: dict[str, Any]) -> None:
    """Results title with elapsed time and a link to the full export page."""
    details = []
    source = get_source_label()
    if source:
        details.append(source)
    if "elapsed_seconds" in result:
        details.append(f"Completed in {format_elapsed(result['elapsed_seconds'])}")
    hint = f"<span>{html.escape(' · '.join(details))}</span>" if details else ""
    title_col, link_col = st.columns([3, 1], vertical_alignment="bottom")
    with title_col:
        html_block(f'<div class="cmd-section">Results{hint}</div>')
    with link_col:
        export_page = st.session_state.get(EXPORT_PAGE_KEY)
        if export_page is not None:
            st.page_link(
                export_page, label="Export results", icon=":material/download:",
            )
        else:
            st.caption("Downloads are on the Pipeline & Export page.")


def _setup_page() -> None:
    """Main workbench page — library input, run, then structures and graphs."""
    ph = render_sidebar()
    inputs = render_library_card(ph)
    if inputs["run_clicked"] and inputs["has_input"]:
        with st.container(key="run_clock", width="content"):
            timer_slot = st.empty()
            timer_slot.markdown(running_timer_html(), unsafe_allow_html=True)
        progress_slot = st.empty()
        progress_slot.progress(0.0, text="Preparing input…")
        started = time.perf_counter()

        def report_progress(completed: int, total: int, label: str) -> None:
            progress_slot.progress(
                completed / total if total else 1.0,
                text=f"{label} · step {completed}/{total}",
            )

        try:
            with st.spinner("Standardizing and calculating…"):
                large_inputs = allow_large_inputs()
                if inputs["file_path"] and inputs["upload_bytes"] is None:
                    read, source = load_path(
                        inputs["file_path"], inputs["smiles_col"],
                        override_max_rows=large_inputs,
                    )
                else:
                    read, source = load_input(
                        inputs["upload_bytes"], inputs["upload_name"],
                        inputs["pasted"], inputs["smiles_col"],
                        override_max_rows=large_inputs,
                    )
                result = run_calculations(
                    read, inputs["ph"], _is_on, _queued_steps(),
                    progress_cb=report_progress,
                )
                result["elapsed_seconds"] = time.perf_counter() - started
                set_result(result)
                set_source_label(source)
        except RowLimitExceededError as exc:
            st.error(
                f"{exc}. Turn on **Allow inputs above the "
                f"{int(get_config().max_rows):,}-row limit** under Options, or raise "
                "`max_rows` in `~/.rdkitai/config.json`, then run again.",
                title="Input exceeds the configured row limit",
                icon=":material/error:",
            )
        except FileNotFoundError as exc:
            st.error(
                str(exc),
                title="Library file not found",
                icon=":material/error:",
            )
        finally:
            timer_slot.empty()
            progress_slot.empty()
    result = get_result()
    if result is None:
        render_ops_reference()
        return
    df = result["df"]
    n_results = int(result.get("n_rows", len(df)))
    _results_heading(result)
    stats([
        (result["n_attempted"], "Input rows"),
        (result["n_loaded"], "Parsed"),
        (result["n_failed"], "Failed to parse"),
        (n_results, "Results"),
    ])
    if result.get("preview_truncated"):
        st.warning(
            f"Large result: structures, graphs and the table use the first "
            f"{len(df):,} of {n_results:,} rows. CSV/SDF downloads contain every row.",
            title="Bounded result preview",
            icon=":material/visibility:",
        )
    render_structure_tab(df, key=f"setup_structures_{get_run_id()}")
    render_graph_tab(df)
    download_panel(
        deferred_downloads(result), n_results, key="run", title="Pipeline & Export"
    )
    tabs = st.tabs(["Table", "Report", "Audit"])
    with tabs[0]:
        render_table_tab(
            df, total_rows=n_results, truncated=bool(result.get("preview_truncated"))
        )
    with tabs[1]:
        render_report_tab(result.get("report", []))
    with tabs[2]:
        render_audit_tab(result)
    render_ops_reference()


def main() -> None:
    mark = asset_path("molforge_mark.png")
    st.set_page_config(
        page_title=BRAND_PRODUCT,
        page_icon=str(mark) if mark else ":material/science:",
        layout="wide", initial_sidebar_state="expanded",
    )
    html_block(CSS)
    lockup = asset_path("molforge_lockup.png") or asset_path("molforge_logo.png")
    if lockup is not None:
        st.logo(str(lockup), size="large", icon_image=str(mark) if mark else None)

    from rdkitai.ui.pages import explore, pipeline, setup_run

    export_page = st.Page(
        pipeline.show, title="Pipeline & Export",
        icon=":material/account_tree:", url_path="pipeline",
    )
    # Pages run from the imported ``rdkitai.app`` module, not this script, so
    # the export page is handed over through the session.
    st.session_state[EXPORT_PAGE_KEY] = export_page
    pg = st.navigation([
        st.Page(setup_run.show, title="Setup & Run",
                icon=":material/science:", url_path="setup",
                help=PAGE_NOTES["Setup & Run"]),
        st.Page(explore.show, title="Explore",
                icon=":material/grid_view:", url_path="explore",
                help=PAGE_NOTES["Explore"]),
        export_page,
    ], position="top")
    page_header(pg.title, PAGE_NOTES.get(pg.title, ""))
    pg.run()
    footer()


def launch_app(port: int = 8501, *, headless: bool = False) -> int:
    import sys

    from streamlit.web import cli as st_cli
    script = str(Path(__file__).resolve())
    argv = [
        "streamlit", "run", script,
        "--server.port", str(int(port)),
        "--server.headless", "true" if headless else "false",
        # Under PyInstaller, streamlit/config.py sees no "site-packages" in its
        # own path, so Streamlit defaults global.developmentMode to True, which
        # then rejects --server.port. Force it off so the packaged app serves.
        "--global.developmentMode", "false",
    ]
    sys.argv = argv
    return int(st_cli.main() or 0)


if __name__ == "__main__":
    main()
