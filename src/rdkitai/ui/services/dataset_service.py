"""Dataset operations for the workbench — parse, run and export.

Every function here is Streamlit-free and unit-testable independently.
"""

from __future__ import annotations

import json
import tempfile
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import IO, Any

import pandas as pd

from rdkitai.engine import REGISTRY
from rdkitai.engine.io_chemdraw import read_cdxml
from rdkitai.engine.io_molecular import read_sdf, read_smiles, write_sdf
from rdkitai.engine.io_tabular import read_csv, write_csv

# ---------------------------------------------------------------------------
# Switch catalog — what the sidebar toggles map to
# ---------------------------------------------------------------------------
ID_CANDIDATES = ("ID", "Name", "name", "Compound", "compound", "Vendor_ID")

#: Rows kept in the UI's working frame for an out-of-core result. Structures,
#: graphs and the table render from this bounded preview; exports stream the
#: full store, so a multi-million-row library is never materialised to render.
RESULT_PREVIEW_ROWS = 50_000
#: Points sampled from the preview for responsive Plotly graphs.
GRAPH_SAMPLE_ROWS = 5_000
#: Rows sent to st.dataframe; the full table is always available as CSV/SDF.
TABLE_PREVIEW_ROWS = 5_000

SWITCH_GROUPS: dict[str, dict[str, Any]] = {
    "Standardization": {
        "help": "Cleans structures before any property is calculated.",
        "switches": [
            {"key": "sanitize", "op": "sanitize", "label": "Sanitize & canonicalize",
             "default": True, "help": "Sanitize and canonicalize every molecule."},
            {"key": "strip_salts", "op": "strip_salts", "label": "Strip salts & neutralize",
             "default": True, "help": "Remove counterions; keep the organic parent."},
            {"key": "canonical_tautomer", "op": "canonical_tautomer",
             "label": "Canonical tautomer", "default": False,
             "help": "Generate the canonical tautomer (may change stereo)."},
            {"key": "strip_stereo", "op": "strip_stereo", "label": "Remove stereochemistry",
             "default": False, "help": "Strip all stereo information."},
        ],
    },
    "Physicochemical": {
        "help": "Core descriptors written as one column per property.",
        "switches": [
            {"key": "mw", "op": "compute_mw", "label": "Molecular weight (MW)",
             "default": True, "help": "Molecular weight, g/mol."},
            {"key": "logp", "op": "compute_logp", "label": "cLogP (Crippen)",
             "default": True, "help": "Wildman-Crippen logP."},
            {"key": "tpsa", "op": "compute_tpsa", "label": "TPSA",
             "default": True, "help": "Topological polar surface area, Å²."},
            {"key": "hbd", "op": "compute_hbd", "label": "H-bond donors (HBD)",
             "default": True, "help": "Number of H-bond donors."},
            {"key": "hba", "op": "compute_hba", "label": "H-bond acceptors (HBA)",
             "default": True, "help": "Number of H-bond acceptors."},
            {"key": "rotb", "op": "compute_rotatablebonds", "label": "Rotatable bonds",
             "default": True, "help": "Number of rotatable bonds."},
            {"key": "heavy", "op": "compute_heavyatoms", "label": "Heavy atoms",
             "default": True, "help": "Number of heavy atoms."},
            {"key": "stereo", "op": "compute_stereocenters", "label": "Stereocentres",
             "default": True, "help": "Number of atom stereocentres."},
            {"key": "qed", "op": "compute_qed", "label": "QED drug-likeness",
             "default": True, "help": "Quantitative estimate of drug-likeness (0–1)."},
            {"key": "fsp3", "op": "compute_fsp3", "label": "Fsp3",
             "default": False, "help": "Fraction of sp3 carbons."},
            {"key": "rings", "op": "compute_ringcount", "label": "Ring count",
             "default": False, "help": "Number of rings."},
            {"key": "arom", "op": "compute_aromaticrings", "label": "Aromatic rings",
             "default": False, "help": "Number of aromatic rings."},
            {"key": "formula", "op": "compute_formula", "label": "Molecular formula",
             "default": False, "help": "Molecular formula (text)."},
            {"key": "inchikey", "op": "compute_inchikey", "label": "InChIKey",
             "default": False, "help": "InChIKey identifier (text)."},
            {"key": "scaffold", "op": "compute_murckoscaffold", "label": "Murcko scaffold",
             "default": False, "help": "Murcko scaffold SMILES (text)."},
        ],
    },
    "Ionization": {
        "help": "Rule-based logD at a chosen pH (triage estimate).",
        "switches": [
            {"key": "logd", "op": "compute_logd", "label": "logD at pH",
             "default": False, "help": "Rule-based logD; set pH below.",
             "params": "logd_ph"},
        ],
    },
    "Alerts & filters": {
        "help": "Structural alerts flag rows; filters remove rows that fail.",
        "switches": [
            {"key": "alerts", "op": "flag_structural_alerts", "label": "Structural alerts",
             "default": False, "help": "Flag Brenk / PAINS structural alerts."},
            {"key": "lipinski", "op": "filter_lipinski", "label": "Filter: Lipinski Ro5",
             "default": False, "help": "Remove rows violating Lipinski's Rule of Five."},
            {"key": "veber", "op": "filter_veber", "label": "Filter: Veber rules",
             "default": False, "help": "Remove rows violating Veber's rules."},
            {"key": "pains", "op": "filter_pains", "label": "Filter: PAINS",
             "default": False, "help": "Remove rows with PAINS alerts."},
        ],
    },
}
# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------
def load_path(
    path: str | Path,
    smiles_col: str = "SMILES",
    *,
    override_max_rows: bool = False,
) -> tuple[Any, str]:
    """Read a file from disk by path, with no browser upload and no size limit.

    This is the route for large libraries: the engine streams the file in
    chunks, so the GUI never holds the whole file in memory. ``override_max_rows``
    bypasses the configured row cap only when the user has opted into it. Returns
    ``(ReadResult, source_label)``.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"No file at {source}")
    suffix = source.suffix.lower()
    if suffix == ".csv":
        return read_csv(
            source, smiles_col=smiles_col, override_max_rows=override_max_rows
        ), source.name
    if suffix == ".cdxml":
        return read_cdxml(source), source.name
    if suffix == ".sdf":
        return read_sdf(source, override_max_rows=override_max_rows), source.name
    return read_smiles(source, override_max_rows=override_max_rows), source.name


def load_input(
    upload_bytes: bytes | None,
    upload_name: str | None,
    pasted: str,
    smiles_col: str,
    *,
    override_max_rows: bool = False,
) -> tuple[Any, str]:
    """Read the input via the engine readers. Returns ``(ReadResult, source_label)``."""
    with tempfile.TemporaryDirectory() as tmp:
        if upload_bytes is not None and upload_name:
            path = Path(tmp) / Path(upload_name).name
            path.write_bytes(upload_bytes)
            suffix = path.suffix.lower()
            if suffix == ".csv":
                return read_csv(
                    path, smiles_col=smiles_col, override_max_rows=override_max_rows
                ), upload_name
            if suffix == ".cdxml":
                return read_cdxml(path), upload_name
            if suffix == ".sdf":
                return read_sdf(
                    path, override_max_rows=override_max_rows
                ), upload_name
            return read_smiles(
                path, override_max_rows=override_max_rows
            ), upload_name
        path = Path(tmp) / "pasted.smi"
        path.write_text(pasted, encoding="utf-8")
        return read_smiles(
            path, override_max_rows=override_max_rows
        ), "pasted SMILES"


def _default_predicate(sw: dict[str, Any]) -> bool:
    """Default predicate: use each switch's declared default (no session state)."""
    return bool(sw.get("default", False))


def _enabled_steps(on_predicate, ph: float) -> list[tuple[str, str, dict[str, Any]]]:
    steps: list[tuple[str, str, dict[str, Any]]] = []
    for group in SWITCH_GROUPS.values():
        for sw in group["switches"]:
            if not on_predicate(sw):
                continue
            params: dict[str, Any] = {}
            if sw.get("params") == "logd_ph":
                params = {"pH": [float(ph)]}
            steps.append((sw["label"], sw["op"], params))
    return steps


def _new_history_entry(before_ds: Any, after_ds: Any, before_len: int) -> Any:
    entries = (
        after_ds.history[before_len:] if after_ds is before_ds else after_ds.history[-1:]
    )
    return entries[-1] if entries else None


def _report_row(
    label: str, op: Any, rows_before: int, rows_after: int, entry: Any
) -> dict[str, Any]:
    n_removed = 0
    n_failures = 0
    if entry is not None:
        n_removed = int(entry.params.get("n_removed", 0) or 0)
        n_failures = int(entry.params.get("n_failure_records", 0) or 0)
    return {
        "step": label, "op": op.name, "category": op.category,
        "tier": op.tier, "output": op.output,
        "rows_before": rows_before, "rows_after": rows_after,
        "n_removed": n_removed, "n_failures": n_failures,
        "status": "ok", "error": "",
    }


def run_calculations(
    read_result: Any,
    ph: float,
    on_predicate=None,
    advanced_steps: list[tuple[str, str, dict[str, Any]]] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    ds = read_result.dataset
    n_loaded = len(ds)
    applied: list[str] = []
    errors: list[str] = []
    report: list[dict[str, Any]] = []
    if on_predicate is None:
        on_predicate = _default_predicate  # pragma: no cover — test-only path
    steps = [
        *_enabled_steps(on_predicate, ph),
        *(advanced_steps or []),
    ]
    for step_number, (label, op_name, params) in enumerate(steps, start=1):
        if op_name not in REGISTRY:
            msg = f"operation '{op_name}' is not registered"
            errors.append(f"{label}: {msg}")
            report.append({
                "step": label, "op": op_name, "category": "", "tier": "",
                "output": "", "rows_before": len(ds), "rows_after": len(ds),
                "n_removed": 0, "n_failures": 0, "status": "error",
                "error": msg,
            })
            if progress_cb is not None:
                progress_cb(step_number, len(steps), label)
            continue
        op = REGISTRY.get(op_name)
        rows_before = len(ds)
        before_len = len(ds.history)
        try:
            new_ds = REGISTRY.execute(op_name, ds, params)
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            report.append({
                "step": label, "op": op.name, "category": op.category,
                "tier": op.tier, "output": op.output,
                "rows_before": rows_before, "rows_after": rows_before,
                "n_removed": 0, "n_failures": 0, "status": "error",
                "error": str(exc),
            })
            if progress_cb is not None:
                progress_cb(step_number, len(steps), label)
            continue
        entry = _new_history_entry(ds, new_ds, before_len)
        applied.append(label)
        report.append(_report_row(label, op, rows_before, len(new_ds), entry))
        ds = new_ds
        if progress_cb is not None:
            progress_cb(step_number, len(steps), label)
    n_rows = len(ds)
    if ds.out_of_core or n_rows > RESULT_PREVIEW_ROWS:
        frame = dataset_preview(ds, RESULT_PREVIEW_ROWS)
    else:
        frame = ds.df.reset_index(drop=True)
    return {
        "dataset": ds, "df": frame,
        "n_rows": n_rows,
        "out_of_core": ds.out_of_core,
        "preview_truncated": len(frame) < n_rows,
        "n_attempted": read_result.n_attempted,
        "n_failed": read_result.n_failed_total,
        "n_loaded": n_loaded, "applied": applied,
        "errors": errors, "report": report,
        "parse_failures": list(read_result.failures),
        "warnings": list(read_result.warnings),
    }


def dataset_preview(dataset: Any, limit: int = RESULT_PREVIEW_ROWS) -> pd.DataFrame:
    """Read at most *limit* rows without materialising an out-of-core dataset."""
    if limit <= 0:
        return pd.DataFrame(columns=dataset.columns)
    chunks: list[pd.DataFrame] = []
    remaining = int(limit)
    for chunk in dataset.iter_chunks(chunk_size=min(int(limit), 10_000)):
        if remaining <= 0:
            break
        part = chunk.iloc[:remaining]
        if len(part):
            chunks.append(part.reset_index(drop=True))
            remaining -= len(part)
    if not chunks:
        return pd.DataFrame(columns=dataset.columns)
    return pd.concat(chunks, ignore_index=True)


def build_downloads(
    dataset: Any, report: list[dict[str, Any]] | None = None
) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "results.csv"
        write_csv(dataset, csv_path)
        out["csv"] = csv_path.read_bytes()
        sdf_path = Path(tmp) / "results.sdf"
        write_sdf(dataset, sdf_path)
        if sdf_path.exists():
            out["sdf"] = sdf_path.read_bytes()
    if report is not None:
        out["report_csv"] = pd.DataFrame(report).to_csv(index=False).encode("utf-8")
        out["report_json"] = json.dumps(report, indent=2).encode("utf-8")
    return out


class DeferredDownloads:
    """Per-result, thread-safe lazy export factory used by download buttons.

    Streamlit calls the button's data callable only when it is clicked. Large
    results are written once to a per-session temporary directory and returned
    as file handles, so the full CSV/SDF is streamed instead of being read back
    into one bytes object.
    """

    def __init__(self, dataset: Any, report: list[dict[str, Any]]) -> None:
        self.dataset = dataset
        self.report = report
        self._lock = threading.Lock()
        self._directory: tempfile.TemporaryDirectory[str] | None = None
        self._paths: dict[str, Path] = {}

    def _ensure_directory(self) -> Path:
        if self._directory is None:
            self._directory = tempfile.TemporaryDirectory(prefix="molforge-download-")
        return Path(self._directory.name)

    def _build(self, key: str) -> Path:
        root = self._ensure_directory()
        if key == "csv":
            path = root / "results.csv"
            write_csv(self.dataset, path)
        elif key == "sdf":
            path = root / "results.sdf"
            write_sdf(self.dataset, path)
        elif key == "report_csv":
            path = root / "report.csv"
            pd.DataFrame(self.report).to_csv(path, index=False, encoding="utf-8")
        elif key == "report_json":
            path = root / "report.json"
            path.write_text(json.dumps(self.report, indent=2), encoding="utf-8")
        else:  # pragma: no cover - guarded by the caller's key list
            raise KeyError(key)
        return path

    def get(self, key: str) -> IO[bytes]:
        with self._lock:
            path = self._paths.get(key)
            if path is None:
                path = self._build(key)
                self._paths[key] = path
            return open(path, "rb")


def deferred_downloads(result: dict[str, Any]) -> dict[str, Callable[[], IO[bytes]]]:
    """Return lazy data callables for every export available for *result*."""
    factory = result.get("_download_factory")
    if factory is None:
        factory = DeferredDownloads(result["dataset"], result.get("report", []))
        result["_download_factory"] = factory
    n_rows = int(result.get("n_rows", len(result["df"])))
    dataset = result["dataset"]
    keys = ["csv"]
    if n_rows > 0 and dataset.smiles_col in dataset.columns:
        keys.append("sdf")
    if result.get("report"):
        keys.extend(["report_csv", "report_json"])
    return {key: partial(factory.get, key) for key in keys}


def smiles_column(df: pd.DataFrame) -> str | None:
    for col in ("CanonicalSMILES", "SMILES", "smiles"):
        if col in df.columns:
            return col
    return None


def id_column(df: pd.DataFrame) -> str | None:
    for col in ID_CANDIDATES:
        if col in df.columns:
            return col
    return None


def format_value(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)
