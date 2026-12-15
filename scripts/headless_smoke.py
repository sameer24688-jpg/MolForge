"""Headless end-to-end smoke for the Streamlit workbench (no browser).

Runs the whole app through Streamlit's own test harness: load a file, run the
engine operations behind the switches, and export a bundle. Exit 0 on success.

    python scripts/headless_smoke.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

APP = ROOT / "src" / "rdkitai" / "app.py"
SAMPLE = "CCO ethanol\nc1ccccc1O phenol\nCC(=O)Oc1ccccc1C(=O)O aspirin\nnot_a_smiles bad\n"


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def _export_page() -> None:
    from rdkitai.ui.pages import pipeline

    pipeline.show()


def main() -> int:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    _check(not at.exception, f"app raised on startup: {[e.value for e in at.exception]}")

    at.text_area[0].input(SAMPLE)
    at.run()
    run_button = [b for b in at.button if b.label == "Run calculations"][0]
    run_button.click()
    at.run()
    _check(not at.exception, f"app raised while running: {[e.value for e in at.exception]}")

    df = at.dataframe[0].value
    _check(len(df) == 3, f"expected 3 parsed rows, got {len(df)}")
    _check("MW" in df.columns, "the MW column was not computed")
    _check(
        any('class="cmd-footer"' in str(m.value) for m in at.markdown),
        "the page footer is missing",
    )
    labels = [d.label for d in at.download_button]
    _check("Download CSV" in labels, "the results-page CSV download is missing")
    _check("Download SDF" in labels, "the results-page SDF download is missing")
    mode = next(s for s in at.selectbox if s.label == "Show structures")
    _check(list(mode.options) == ["One row", "Selected rows", "All rows"],
           "the structure row-selection modes are missing")

    # The full export page offers the same result files with this run's result.
    export = AppTest.from_function(_export_page, default_timeout=180)
    export.session_state["_ui_result"] = at.session_state["_ui_result"]
    export.run()
    _check(not export.exception, f"export page raised: {[e.value for e in export.exception]}")
    labels = [d.label for d in export.download_button]
    _check(any("CSV" in label for label in labels), "the CSV download is missing")
    _check(any("SDF" in label for label in labels), "the SDF download is missing")

    # CDXML input round-trips through the same reader the uploader uses.
    import pandas as pd

    from rdkitai.app import build_downloads, load_input
    from rdkitai.engine.dataset import Dataset
    from rdkitai.engine.io_chemdraw import write_cdxml
    from rdkitai.engine.io_molecular import read_smiles
    from rdkitai.project.report_export import export_bundle

    with tempfile.TemporaryDirectory() as tmp:
        plate = Path(tmp) / "plate.cdxml"
        write_cdxml(Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1O"]})), plate)
        read, _label = load_input(plate.read_bytes(), "plate.cdxml", "", "SMILES")
        _check(len(read.dataset) == 2, "CDXML input did not load")

        downloads = build_downloads(read.dataset)
        _check("csv" in downloads and "sdf" in downloads, "downloads were not built")

        source = Path(tmp) / "library.smi"
        source.write_text(SAMPLE, encoding="utf-8")
        dataset = read_smiles(source).dataset
        result = export_bundle(dataset, Path(tmp) / "bundle", with_html=False)
        _check(result.complete, "the export bundle was incomplete")

    print("Headless workbench smoke: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
