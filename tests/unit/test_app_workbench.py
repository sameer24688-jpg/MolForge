"""Headless smoke tests for the Streamlit workbench (rdkitai.app).

Uses Streamlit's own ``AppTest`` harness, so the real script runs: the sidebar
switches, a pasted library, and the calculation run all execute against the real
engine. No browser and no network are involved.
"""

from __future__ import annotations

from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[2] / "src" / "rdkitai" / "app.py"

SAMPLE = "CCO ethanol\nc1ccccc1O phenol\nnot_a_smiles bad\n"


@pytest.fixture()
def app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP), default_timeout=180)


def test_app_starts_without_a_dataset(app):
    app.run()
    assert not app.exception
    # The sidebar exposes every calculation as an on/off switch.
    assert len(app.toggle) >= 20
    assert [e.label for e in app.sidebar.expander] == ["Options"]


def test_pasted_library_runs_calculations(app):
    app.run()
    app.text_area[0].input(SAMPLE)
    app.run()
    run_button = [b for b in app.button if b.label == "Run calculations"][0]
    run_button.click()
    app.run()

    assert not app.exception
    df = app.dataframe[0].value
    # Two valid molecules parsed; the bad SMILES is dropped, not crashed on.
    assert list(df.columns[:1]) == ["SMILES"]
    assert len(df) == 2
    assert "MW" in df.columns and "LogP" in df.columns
    assert df.iloc[0]["MW"] == pytest.approx(46.069, abs=0.01)


def test_footer_renders_product_and_license(app):
    app.run()
    footer = next(m.value for m in app.markdown if 'class="cmd-footer"' in str(m.value))
    assert "MolForge" in footer
    assert "MIT License" in footer


def _export_page():
    from rdkitai.ui.pages import pipeline

    pipeline.show()


@pytest.fixture()
def export_app():
    """The Pipeline & Export page with a finished run in the session."""
    from streamlit.testing.v1 import AppTest

    from rdkitai.app import load_input, run_calculations
    from rdkitai.ui.state import _KEY_RESULT

    read, _ = load_input(None, None, SAMPLE, "SMILES")
    page = AppTest.from_function(_export_page, default_timeout=180)
    page.session_state[_KEY_RESULT] = run_calculations(read, 7.4)
    return page


def test_csv_and_sdf_downloads_are_offered(export_app):
    export_app.run()

    assert not export_app.exception
    labels = [d.label for d in export_app.download_button]
    assert any("CSV" in label for label in labels), labels
    assert any("SDF" in label for label in labels), labels
    assert any("pipeline.py" in label for label in labels), labels


def test_pipeline_script_is_standalone_and_has_no_temp_paths():
    import tempfile

    from rdkitai.app import load_input, run_calculations
    from rdkitai.ui.pages.pipeline import pipeline_script

    read, _ = load_input(None, None, SAMPLE, "SMILES")
    script = pipeline_script(run_calculations(read, 7.4)["dataset"], "library.smi")

    compile(script, "pipeline.py", "exec")
    assert "'library.smi'" in script
    assert "'molforge_results.csv'" in script
    assert Path(tempfile.gettempdir()).name not in script
    assert "import rdkitai" not in script and "from rdkitai" not in script


def test_run_page_restores_csv_and_sdf_downloads(app):
    app.run()
    app.text_area[0].input(SAMPLE)
    app.run()
    [b for b in app.button if b.label == "Run calculations"][0].click()
    app.run()

    assert not app.exception
    labels = [d.label for d in app.download_button]
    assert "Download CSV" in labels
    assert "Download SDF" in labels
    assert len(app.get("page_link")) == 1
    assert any("Completed in 00:00:" in str(m.value) for m in app.markdown)
    assert app.session_state["_ui_result"]["elapsed_seconds"] >= 0


def test_structure_viewer_supports_one_selected_and_all_rows(app):
    app.run()
    app.text_area[0].input(SAMPLE)
    app.run()
    [b for b in app.button if b.label == "Run calculations"][0].click()
    app.run()

    mode = next(s for s in app.selectbox if s.label == "Show structures")
    assert list(mode.options) == ["One row", "Selected rows", "All rows"]
    assert any('class="cmd-mol"' in str(m.value) for m in app.markdown)

    mode.select("Selected rows")
    app.run()
    rows = next(m for m in app.multiselect if m.label == "Rows")
    rows.set_value([0, 1])
    app.run()
    cards = sum(str(m.value).count('class="cmd-mol-card"') for m in app.markdown)
    assert cards == 2

    mode = next(s for s in app.selectbox if s.label == "Show structures")
    mode.select("All rows")
    app.run()
    cards = sum(str(m.value).count('class="cmd-mol-card"') for m in app.markdown)
    assert cards == 2


def test_library_input_and_run_button_are_in_the_main_area(app):
    app.run()
    assert len(app.main.text_area) == 1
    assert len(app.sidebar.text_area) == 0
    assert any(b.label == "Run calculations" for b in app.main.button)
    # The sidebar keeps the calculation switches.
    assert len(app.sidebar.toggle) >= 20


def test_cdxml_input_is_supported(tmp_path):
    import pandas as pd

    from rdkitai.app import build_downloads, load_input, run_calculations
    from rdkitai.engine.dataset import Dataset
    from rdkitai.engine.io_chemdraw import write_cdxml

    source = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1O"]}))
    path = tmp_path / "plate.cdxml"
    assert write_cdxml(source, path) == 2

    read, label = load_input(path.read_bytes(), "plate.cdxml", "", "SMILES")
    assert label == "plate.cdxml"
    assert len(read.dataset) == 2

    result = run_calculations(read, 7.4)
    assert len(result["df"]) == 2

    downloads = build_downloads(result["dataset"])
    assert b"SMILES" in downloads["csv"]
    # One SDF record per molecule.
    assert downloads["sdf"].count(b"$$$$") == 2
    downloads = build_downloads(result["dataset"])
    assert b"SMILES" in downloads["csv"]
    # One SDF record per molecule.
    assert downloads["sdf"].count(b"$$$$") == 2


# ---------------------------------------------------------------------------
# Advanced operations & the run report
# ---------------------------------------------------------------------------
def _find_frame(app, column: str):
    """Return the first st.dataframe whose columns contain *column*.
    Checks both the main area and the sidebar (AppTest surfaces sidebar
    dataframes in ``app.sidebar.dataframe``).
    """
    for source in (app, app.sidebar):
        for element in source.dataframe:
            columns = list(getattr(element.value, "columns", []))
            if column in columns:
                return element.value
    return None


def test_all_operations_browser_lists_every_op(app):
    from rdkitai.engine import REGISTRY

    app.run()
    # The reference table sits in a collapsed expander in the main area.
    assert any("Operation reference" in (e.label or "") for e in app.main.expander)
    browser = _find_frame(app, "Operation")
    assert browser is not None, "all-operations browser missing after expanding"
    assert len(browser) == len(REGISTRY)
    assert "merge_datasets" in set(browser["Operation"])
    assert (browser["Runnable"] == "no").sum() >= 1


def test_advanced_op_can_be_queued_and_run(app):
    app.run()
    app.text_area[0].input(SAMPLE)
    app.run()

    picker = next(s for s in app.selectbox if s.label == "Operation")
    choice = next(c for c in picker.options if c.endswith("substructure_match"))
    picker.select(choice)
    app.run()

    # The generated form exposes the required `smarts` parameter.
    smarts = next(t for t in app.text_input if t.label == "smarts")
    smarts.input("c1ccccc1")
    app.run()

    next(b for b in app.button if b.label == "Add to run queue").click()
    app.run()
    next(b for b in app.button if b.label == "Run calculations").click()
    app.run()

    assert not app.exception
    results = _find_frame(app, "SMILES")
    assert "Match" in results.columns
    report = _find_frame(app, "step")
    assert report is not None
    assert "substructure_match" in set(report["op"])


def test_report_downloads_are_offered(export_app):
    export_app.run()

    labels = [d.label for d in export_app.download_button]
    assert any("report (CSV)" in label for label in labels), labels
    assert any("report (JSON)" in label for label in labels), labels


def test_library_can_be_loaded_by_path_without_upload(tmp_path):
    from rdkitai.app import load_path, run_calculations

    library = tmp_path / "library.smi"
    library.write_text(SAMPLE, encoding="utf-8")
    read, label = load_path(str(library))
    assert label == "library.smi"
    assert len(read.dataset) == 2
    assert len(run_calculations(read, 7.4)["df"]) == 2


def test_missing_library_path_is_reported(tmp_path):
    from rdkitai.app import load_path

    with pytest.raises(FileNotFoundError):
        load_path(str(tmp_path / "nope.smi"))


def test_run_calculations_reports_each_step():
    from rdkitai.app import load_input, run_calculations

    read, _ = load_input(None, None, SAMPLE, "SMILES")
    result = run_calculations(
        read, 7.4, advanced_steps=[("compute_sa_score", "compute_sa_score", {})]
    )

    report = result["report"]
    assert "compute_sa_score" in [row["op"] for row in report]
    assert all(row["status"] == "ok" for row in report)
    assert "SA_Score" in result["df"].columns
    # Basic defaults still ran first.
    assert any(row["op"] == "sanitize" for row in report)


def test_run_calculations_row_producing_step_replaces_dataset():
    from rdkitai.app import load_input, run_calculations

    read, _ = load_input(None, None, "c1ccccc1 benzene\nCCO ethanol\n", "SMILES")
    steps = [("rgroup_decompose", "rgroup_decompose", {"core_smarts": "c1ccccc1"})]
    result = run_calculations(read, 7.4, advanced_steps=steps)

    row = result["report"][-1]
    assert row["op"] == "rgroup_decompose"
    assert row["status"] == "ok"
    assert row["rows_before"] == 2
    assert row["rows_after"] < row["rows_before"]  # only the matched core survives


def test_build_downloads_includes_report():
    import json

    from rdkitai.app import build_downloads, load_input, run_calculations

    read, _ = load_input(None, None, SAMPLE, "SMILES")
    result = run_calculations(read, 7.4)
    downloads = build_downloads(result["dataset"], result["report"])

    assert b"op" in downloads["report_csv"]
    payload = json.loads(downloads["report_json"].decode("utf-8"))
    assert isinstance(payload, list) and payload
    assert "op" in payload[0]


# ---------------------------------------------------------------------------
# MolForge brand & logo
# ---------------------------------------------------------------------------
def test_bundled_logo_asset_is_valid_svg():
    import xml.etree.ElementTree as ET

    from rdkitai.app import _ASSETS

    svg = _ASSETS / "molforge_logo.svg"
    assert svg.is_file()
    assert ET.parse(svg).getroot().tag.endswith("svg")


def test_title_bar_shows_page_name_and_tagline(app):
    from rdkitai.ui.theme import BRAND_TAGLINE

    app.run()
    bar = next(m.value for m in app.markdown if 'class="cmd-topbar"' in str(m.value))
    assert "Setup &amp; Run" in bar
    assert BRAND_TAGLINE in bar
    assert "RDKit" not in bar


def test_sidebar_logo_and_tab_icon_assets_are_transparent():
    from PIL import Image

    from rdkitai.app import _ASSETS

    for name in ("molforge_lockup.png", "molforge_mark.png"):
        with Image.open(_ASSETS / name) as image:
            assert image.mode == "RGBA", name
            low, high = image.getchannel("A").getextrema()
            assert low == 0 and high == 255, name
    with Image.open(_ASSETS / "molforge_lockup.png") as lockup:
        # Mark and wordmark side by side: clearly wider than tall.
        assert lockup.width > 2 * lockup.height
    with Image.open(_ASSETS / "molforge_mark.png") as mark:
        assert mark.width == mark.height


def test_gui_has_no_visible_rdkit_or_cmd_lssr_branding(app):
    app.run()
    visible = " ".join(
        str(m.value) for m in app.markdown
        if "<style>" not in str(m.value)  # skip the CSS block
    )
    assert "RDKit" not in visible
    assert "CMD-LSSR" not in visible
    assert "MolForge" in visible


def test_bundled_logo_png_is_transparent():
    from PIL import Image

    from rdkitai.app import _ASSETS

    png = _ASSETS / "molforge_logo.png"
    assert png.is_file()
    with Image.open(png) as image:
        assert image.mode == "RGBA"
        low, high = image.getchannel("A").getextrema()
        # Transparent background, solid artwork.
        assert low == 0 and high == 255
        # All four corners are background, so they must be see-through.
        w, h = image.size
        for corner in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            assert image.getpixel(corner)[3] == 0


def test_navigation_has_no_assistant_page(app):
    pages = APP.parent / "ui" / "pages"
    assert not (pages / "assistant.py").exists()
    assert "assistant" not in APP.read_text(encoding="utf-8").lower()

    app.run()
    assert not app.exception
    visible = " ".join(str(m.value) for m in app.markdown)
    assert "AI Assistant" not in visible



def test_sdf_upload_uses_the_molecular_reader(tmp_path):
    import pandas as pd

    from rdkitai.app import load_input
    from rdkitai.engine.dataset import Dataset
    from rdkitai.engine.io_molecular import write_sdf

    source = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1O"]}))
    path = tmp_path / "library.sdf"
    write_sdf(source, path)
    read, label = load_input(path.read_bytes(), path.name, "", "SMILES")
    assert label == "library.sdf"
    assert len(read.dataset) == 2


def test_deferred_downloads_stream_files_once_on_demand():
    from rdkitai.app import load_input, run_calculations
    from rdkitai.ui.services.dataset_service import deferred_downloads

    read, _ = load_input(None, None, SAMPLE, "SMILES")
    result = run_calculations(read, 7.4)
    downloads = deferred_downloads(result)
    factory = result["_download_factory"]
    assert factory._paths == {}

    with downloads["csv"]() as handle:
        assert b"SMILES" in handle.read()
    csv_path = factory._paths["csv"]
    with downloads["csv"]() as handle:
        assert handle.read() == csv_path.read_bytes()
    assert factory._paths["csv"] == csv_path
    with downloads["sdf"]() as handle:
        assert handle.read().count(b"$$$$") == 2


def test_large_result_uses_a_bounded_out_of_core_preview(monkeypatch, tmp_path):
    from rdkitai.core.config import get_config
    from rdkitai.engine.io_molecular import read_smiles
    from rdkitai.ui.services import dataset_service

    path = tmp_path / "library.smi"
    path.write_text("\n".join(["CCO"] * 60) + "\n", encoding="utf-8")
    config = get_config()
    monkeypatch.setattr(config, "in_memory_row_limit", 10)
    monkeypatch.setattr(config, "max_rows", 1_000)
    monkeypatch.setattr(dataset_service, "RESULT_PREVIEW_ROWS", 25)

    read = read_smiles(path, chunk_rows=16)
    result = dataset_service.run_calculations(
        read, 7.4, on_predicate=lambda _switch: False
    )
    assert result["out_of_core"] is True
    assert result["n_rows"] == 60
    assert len(result["df"]) == 25
    assert result["preview_truncated"] is True
    # The full dataset must remain store-backed, not materialised by the UI.
    assert result["dataset"].out_of_core is True
    result["dataset"].close_store()


def test_row_limit_is_explained_and_large_input_can_be_enabled(app, monkeypatch):
    from rdkitai.core.config import get_config

    monkeypatch.setattr(get_config(), "max_rows", 2)
    app.run()
    app.text_area[0].input("CCO\nc1ccccc1O\nCC(=O)O\n")
    app.run()
    [b for b in app.button if b.label == "Run calculations"][0].click()
    app.run()

    assert app.error
    message = str(app.error[0].value)
    assert "max_rows" in message
    assert "Turn on" in message
    assert app.session_state.get("_ui_result") is None

    toggle = next(t for t in app.toggle if t.label.startswith("Allow inputs above"))
    toggle.set_value(True)
    app.run()
    [b for b in app.button if b.label == "Run calculations"][0].click()
    app.run()

    assert not app.exception
    assert len(app.session_state["_ui_result"]["df"]) == 3


def test_pipeline_downloads_remain_available_without_operations():
    from streamlit.testing.v1 import AppTest

    from rdkitai.app import load_input, run_calculations
    from rdkitai.ui.state import _KEY_RESULT

    read, _ = load_input(None, None, SAMPLE, "SMILES")
    page = AppTest.from_function(_export_page, default_timeout=180)
    page.session_state[_KEY_RESULT] = run_calculations(
        read, 7.4, on_predicate=lambda _switch: False
    )
    page.run()
    assert not page.exception
    labels = [d.label for d in page.download_button]
    assert "Download CSV" in labels
    assert "Download SDF" in labels


def test_calculation_reports_progress_for_every_step():
    from rdkitai.app import load_input, run_calculations

    read, _ = load_input(None, None, SAMPLE, "SMILES")
    events = []
    result = run_calculations(
        read, 7.4,
        progress_cb=lambda done, total, label: events.append((done, total, label)),
    )
    assert [done for done, _total, _label in events] == list(range(1, len(events) + 1))
    assert len(events) == len(result["report"])
    assert all(total == len(events) for _done, total, _label in events)


def test_large_library_row_number_parser():
    from rdkitai.ui.components.layout import parse_row_numbers

    assert parse_row_numbers("1, 2; 2 3", 3) == [0, 1, 2]
    assert parse_row_numbers("", 3) == []
    with pytest.raises(ValueError, match="outside"):
        parse_row_numbers("4", 3)
    with pytest.raises(ValueError, match="whole row numbers"):
        parse_row_numbers("one", 3)


def test_digital_timer_markup_and_duration_format():
    from rdkitai.ui.components.run_timer import format_elapsed, running_timer_html
    from rdkitai.ui.theme import CSS

    assert format_elapsed(0) == "00:00:00"
    assert format_elapsed(3661.9) == "01:01:01"
    markup = running_timer_html()
    assert 'role="timer"' in markup
    assert "cmd-flask" in markup
    assert "<script" not in markup
    assert "@property --mf-tick" in CSS
    assert ".st-key-run_clock" in CSS


def test_large_transparent_watermark_is_bundled_and_embedded():
    from PIL import Image

    from rdkitai.app import _ASSETS
    from rdkitai.ui.theme import CSS

    with Image.open(_ASSETS / "molforge_watermark.png") as image:
        assert image.mode == "RGBA"
        assert image.width >= 800
        low, high = image.getchannel("A").getextrema()
        assert low == 0
        assert 0 < high <= 20
    assert "background-image: url(\"data:image/png;base64," in CSS
    assert "background-attachment: fixed" in CSS

