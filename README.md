# MolForge

A privacy-conscious application that runs RDKit operations from a
natural-language prompt, with a Streamlit web workbench, for IP-protected
medicinal chemistry work.

**The contract:** the LLM is a *planner*, never a data processor. It emits a
JSON plan of registered operation names; RDKit executes them locally; only
non-structural summaries (column names, row counts, aggregates) may reach a
provider.

> **Status: research prototype.** The interface is a **Streamlit** workbench
> (CPU-only; no CUDA packaging). Read [§12 Known gaps](ARCHITECTURE.md#12-known-gaps)
> before relying on any feature.
>
> **Not for clinical, diagnostic, or regulatory use.** Computed values are
> hypotheses to confirm experimentally. See [CHEMISTRY_POLICY.md](CHEMISTRY_POLICY.md).

## What it does

| Area | Capability |
|---|---|
| **Data** | Read and write `.smi`, `.txt` (SMILES list), `.mol`, `.sdf`, `.csv`, `.tsv`, `.cdxml` (ChemDraw). Binary `.cdx` needs an optional bridge. |
| **Downloads** | The workbench exports the result set as **CSV** (every column) and **SDF** (2D structures + properties as data fields), plus a per-step **run report** (CSV/JSON). |
| **Operations** | 95 registered, schema-validated operations: standardization, descriptors (incl. rule-based logD at pH), filters (Lipinski, Veber, PAINS, 12 industrial rule sets), search (substructure, similarity, MCS), clustering, scaffolds, a screening scorecard, docking import and transforms. |
| **Basic & advanced operations** | Routine properties are one-click **basic** switches; every other registered op is reachable from the **Advanced operations** panel — pick it, fill its schema-generated parameters, and add it to the run queue. An **All operations** browser lists the whole registry with category, tier and description. |
| **Inputs** | Upload a CSV, SDF, SMILES list (`.smi`/`.txt`) or a ChemDraw `.cdxml` plate, use a local file path, or paste SMILES. |
| **Presets** | Versioned workflows `clean-v1`, `triage-v1`, `screen-v1`, `analog-v1`. Each resolves to explicit operations before it runs. |
| **Scorecard** | SA score, CNS-MPO (Wager 2010), BBB score (Gupta 2019), chemical class, structural-alert flags and an A–D compound grade with a written rationale — all computed locally from RDKit plus published rule tables, with no model file and no ADMET ML. |
| **Docking** | Report readiness (salts, size, undefined stereocentres, optional ETKDG embed), import AutoDock Vina / Glide / CSV scores by ligand id, and rank on a weighted composite with hidden-gem flags. MolForge does not dock. |
| **Structures & graphs** | Post-run structures directly beneath the upload panel, with *One row*, *Selected rows* and paged *All rows* modes, a property panel, and Plotly distribution/scatter graphs. A digital elapsed-time clock and animated flask remain live during calculations. |
| **Result bundle** | `results.sdf` (2D coordinates + properties) + a short `results.csv` + the full `results_full.csv` audit table + an HTML contact sheet. |
| **Reproducibility** | Export a session as a standalone `pipeline.py`, a Jupyter notebook, or a pytest file; save/replay a `project.json` session. |
| **AI assistant** | Prompt → plan preview → approved steps. Schema-only context, strict egress filtering, an audit record per call, and the app works fully with no API key. |
| **Large libraries** | Above 250k rows the dataset moves to a chunked Parquet store; ingest, filter, sort and export stream in bounded chunks. Files above the configured `max_rows` limit (100,000,000 by default) require the explicit **Large libraries** opt-in under Options; the UI then renders a bounded preview while downloads keep every row. |
| **Scale search** | Optional FPSim2 index above 250k rows, optional CUDA backend, with an explicit fallback message when a GPU is unavailable. |
| **Undo** | Every operation can be undone, within a memory budget. Older states spill to disk. |
| **Atomic operations** | An operation that fails or is cancelled leaves the dataset byte-identical (I14). |
| **Failure triage** | Parse, standardization and filter failures are recorded per row and exportable as `*.failures.csv`. |
| **Column lineage** | Derived columns keep their SMILES digest; a molecule transform flags them stale (grid `⚠`, export warning) or recomputes them. |
| **Privacy** | Strict tier by default: structures never leave the machine. Keys are stored in the OS keyring. |
| **Usage report** | Opt-in local log of op names and timings (never structures). `rdkitai usage --report`. |

Architecture, module map, and the privacy enforcement chain are in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Install

Requires Python 3.12. The workbench runs on Windows, Linux and macOS (it opens
in a browser, so any OS with Python works).

```powershell
uv venv .venv --python 3.12
uv pip install -e ".[dev]"
```

Optional extras: `pip install -e ".[fpsim2]"` for the FPSim2 similarity index
(above 250k rows) and `.[gpu]` for the CUDA backend. The base build runs without
either.

Binary `.cdx` support is **optional**. It needs OpenBabel and a checkout of
Convertia with `sdf_csv_converter`, pointed to by `CONVERTIA_PATH`. CDXML works
without either.

## Run

**Streamlit workbench:**

```powershell
.\run_rdkitai.bat
# or
.venv\Scripts\python.exe -m rdkitai.cli gui
```

The workbench opens at <http://localhost:8501>. Flags: `--port 8502` and
`--headless` (do not open a browser; for a remote machine).

**Headless:**

```powershell
.venv\Scripts\python.exe -m rdkitai.cli convert input.smi output.sdf
.venv\Scripts\python.exe -m rdkitai.cli convert input.smi output3d.sdf --gen3d
.venv\Scripts\python.exe -m rdkitai.cli properties input.smi output.csv
.venv\Scripts\python.exe -m rdkitai.cli usage --report
.venv\Scripts\python.exe -m rdkitai.cli diagnostics --out support.zip
```

`diagnostics` writes a support bundle (versions, sanitised configuration, the
last 500 log lines, op timings) that contains **no structures** — no SMILES, no
InChI, no fingerprints.

## Configuration

Optional settings go in `~/.rdkitai/config.json`. It is read when the CLI starts.
A malformed file falls back to defaults. Examples:

```json
{
  "privacy_tier": "strict",
  "usage_telemetry": false,
  "n_jobs": 1
}
```

`privacy_tier` is `strict`, `redacted`, or `local_only`. Usage telemetry is off by
default. The full list of tunables is in `src/rdkitai/core/config.py`.

## Test

```powershell
.venv\Scripts\python.exe -m pytest        # unit/regression/privacy; ~2 min
```

A bare `pytest` already excludes the `slow` and `perf` markers (set in
`pyproject.toml`), because the perf entry records the 100k-row baseline
(`tests/performance/baseline.json`) and the slow set takes ~16 minutes. Run them
explicitly:

```powershell
.venv\Scripts\python.exe -m pytest -m slow           # 500k clustering, soak, pools
.venv\Scripts\python.exe -m pytest -m perf           # re-records the baseline
.venv\Scripts\python.exe -m pytest -m "not gpu"      # everything (slow + perf)
```

The PR gate (`unit`, `regression`, `privacy`, `property`, `integration`)
is green on Windows and Ubuntu via `.github/workflows/ci.yml`. Nightly runs the
full suite plus the performance budgets (`.github/workflows/nightly.yml`).

Chemistry is pinned by `tests/regression/test_golden.py` + `baseline.json`
(20 reference molecules, descriptor values, logD, fingerprint bit hashes, the
salt table, R-group output, preset expansion). Regenerate deliberately only:

```powershell
.venv\Scripts\python.exe scripts\make_chemistry_baseline.py
```

## Repository layout

```
src/rdkitai/
  core/       configuration, paths, logging, usage telemetry, run locks
  privacy/    tiers, redaction, egress filter, audit log
  engine/     dataset, registry, ops_*, scorecard.py, docking.py, presets, packs,
              executor, fp/, I/O
  project/    script / notebook / pytest export (with the emit_* helpers),
              export profiles, config I/O, scaffold
  ai/         providers, key store, planner, plan validation, egress counter
  ui/         theme, session state, shared components, pages, dataset service
  app.py      Streamlit workbench entry point
tests/        unit, regression, privacy, property, integration, stability, performance
```

## Documents

| File | Purpose |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Layers, contracts, module map, known gaps, decisions |
| [PRIVACY.md](PRIVACY.md) | Privacy tiers and what may leave the machine |
| [CHEMISTRY_POLICY.md](CHEMISTRY_POLICY.md) | Limits on the chemistry results |
| [TESTING.md](TESTING.md) | Portable build guide and verification checks |
| [CHANGELOG.md](CHANGELOG.md) | What changed in each release |

## License

MIT — see [LICENSE](LICENSE). Also read [PRIVACY.md](PRIVACY.md) and
[CHEMISTRY_POLICY.md](CHEMISTRY_POLICY.md).

## Third-party notices

Runtime dependencies, in dependency order. `tests/unit/test_notices.py` fails if
a dependency listed in `pyproject.toml` has no row here.

| Component | License | Notice |
|---|---|---|
| RDKit | BSD-3-Clause | Copyright (C) 2006-2024 Greg Landrum and the RDKit open-source project |
| Streamlit | Apache-2.0 | Copyright (C) Streamlit Inc. |
| Plotly | MIT | Copyright (C) Plotly, Inc. |
| pandas | BSD-3-Clause | Copyright (C) the pandas development team |
| NumPy | BSD-3-Clause | Copyright (C) the NumPy developers |
| PyYAML | MIT | Copyright (C) Kirill Simonov |
| nbformat | BSD-3-Clause | Copyright (C) the Jupyter Development Team |
| tomli-w | MIT | Copyright (C) Taneli Hukkinen |
| openai | Apache-2.0 | Copyright (C) OpenAI |
| keyring | MIT | Copyright (C) the Python Packaging Authority |
| tqdm | MPL-2.0 AND MIT | Copyright (C) the tqdm developers |
| jsonschema | MIT | Copyright (C) Julian Berman |
| pyarrow | Apache-2.0 | Copyright (C) the Apache Software Foundation |
| FPSim2 (optional `[fpsim2]`) | MIT | Copyright (C) the FPSim2 authors (Chembl) |
| PyTables / HDF5 (via FPSim2) | BSD-3-Clause | Copyright (C) the PyTables authors; HDF5: Copyright (C) the HDF Group |
| CuPy (optional `[gpu]`, `cupy-cuda12x`) | MIT | Copyright (C) Preferred Networks, Inc. |
| Convertia (optional, binary `.cdx` only) | MIT | Copyright (C) the Convertia authors |

Dev-only tooling (`pytest`, `hypothesis`, `ruff`, `black`, `psutil`) is not
shipped in a release artefact.
