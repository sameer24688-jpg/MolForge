# MolForge

[![CI](https://github.com/sameer24688-jpg/MolForge/actions/workflows/ci.yml/badge.svg)](https://github.com/sameer24688-jpg/MolForge/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center">
  <img src="src/rdkitai/assets/molforge_logo.png" alt="MolForge — Cheminformatics, without the coding" width="420"/>
</p>

**Run reproducible RDKit workflows without writing boilerplate scripts — and without sending proprietary structures to the cloud.**

**MolForge** is an open-source, local-first cheminformatics workbench and CLI built on **RDKit** and **Streamlit** for medicinal chemistry triage, library cleanup, descriptor calculation, screening scorecards, and structure exploration. Every calculation runs locally on your CPU. When the optional AI planner is used, the LLM acts strictly as a *planner*, never a data processor: it emits a JSON plan of registered operation names from schema-only summaries (column names, row counts, numeric aggregates), and RDKit executes those steps on your machine.

**Free and open source (MIT).** Free to use, modify, and redistribute in academic and commercial research.

> **Status: research prototype.** The workbench runs CPU-only with no GPU requirement.
> Read [§12 Known gaps](ARCHITECTURE.md#12-known-gaps) before relying on any feature.
>
> **Not for clinical, diagnostic, or regulatory use.** Computed values are hypotheses to confirm experimentally. See [CHEMISTRY_POLICY.md](CHEMISTRY_POLICY.md).

---

## Why MolForge?

Routine medicinal chemistry analysis often means stitching together ad-hoc notebooks, one-off filter scripts, and manual exports — or risking IP leaks by pasting compound sets into cloud tools. MolForge puts the standard workflow in one local workbench:

- **No-code workbench + full CLI** — toggle routine standardization, descriptors, logD, and alert filters on or off in the browser, or queue any of **95 registered, schema-validated operations** with typed parameter inputs.
- **Privacy by code, not just policy** — under the default **Strict** tier, SMILES, InChI, molblocks, depictions, and fingerprints never leave the machine. An egress filter scans outbound AI payloads and fails closed on any structural match. API keys stay in the OS keyring, and the entire app works offline with no API key.
- **Built for real library sizes** — libraries above 250,000 rows spill automatically to an out-of-core chunked Parquet store; ingest, filtering, sorting, and CSV/SDF export stream in bounded memory, while the UI stays responsive on a bounded preview.
- **Every molecule accounted for** — every operation preserves the `n_input == n_output + n_failed` invariant, records failed rows with reasons (`*.failures.csv`), tracks column lineage when structures change, and rolls back atomically on failure or cancellation.
- **One-click reproducibility** — export any session as a standalone Python script (`pipeline.py`, no `rdkitai` import required), a Jupyter notebook, a pytest file, or a complete result bundle (`results.sdf` with 2D coordinates, `results.csv`, `results_full.csv`, and an HTML contact sheet).
- **Local screening scorecard & docking triage** — compute Ertl SA score, Wager CNS-MPO, Gupta BBB score, chemical class, PAINS/Brenk/industrial alerts, Delaney ESOL solubility class, and A–D compound grades locally from RDKit + published rules, or import AutoDock Vina / Glide / CSV docking scores for composite ranking.

---

## Quick Start for Users

1. **Launch the workbench** — run `.\run_rdkitai.bat` (Windows), `rdkitai gui`, or unzip the portable Windows release and double-click `Run MolForge.bat`. Your browser opens at <http://localhost:8501>.
2. **Load a compound library** — on **Setup & Run**, upload a `.csv`, `.smi`, `.txt`, `.sdf`, or ChemDraw `.cdxml` file (up to 200 MB), enter a local file path for multi-million-row libraries, or paste SMILES directly.
3. **Choose calculations** — open **Options** in the left sidebar. Toggle routine steps (*Standardization*, *Physicochemical*, *Ionization / logD at pH*, *Alerts & filters*) or queue any of the 95 operations under **Advanced operations**.
4. **Run and inspect** — click **Run calculations**. Browse 2D structures (*One row*, *Selected rows*, or paged *All rows*), inspect per-compound property cards, explore Plotly distributions and scatter plots, and review the **Table**, **Report**, and **Audit** tabs.
5. **Export reproducible outputs** — download **CSV**, **SDF** (2D coordinates + computed properties), per-step **run reports** (CSV/JSON), or a standalone **`pipeline.py`** script from **Pipeline & Export** to replay the exact same chemistry anywhere.

---

## Scale, Output Data Sizes & Hardware Advice

MolForge supports up to **100,000,000 (100M) molecules** by default (`config.max_rows = 100_000_000`), with an explicit **Large libraries** toggle under **Options** to override that cap if needed. Libraries above **250,000 rows** switch automatically from an in-memory DataFrame to an append-only chunked Parquet store (`50,000` rows per chunk), while the workbench renders bounded previews (`50,000` rows for structures, `5,000` points for Plotly charts, `5,000` rows for the table) and streams the full dataset on export.

### Measured baseline & capacity planning

Peak RSS below 250k rows is measured by `tests/performance/baseline.json` (42 descriptors, Windows Python 3.12, RDKit 2026.09.1). Output sizes scale with molecule size and column count; typical drug-like molecules with the default 9 physicochemical descriptors (~12 columns total) produce roughly **90–150 bytes/row as CSV** and **1.1–2.5 KB/row as 2D SDF** (more when exporting the full 39+ descriptor set or 3D conformers).

| Library size | Storage mode | Approx. output CSV size (default descriptors) | Approx. output 2D SDF size | Temp Parquet store (on disk) | Recommended RAM | Practical advice |
|---|---|---|---|---|---|---|
| **1,000 – 10,000** | In-memory | ~0.1 – 1.5 MB | ~1.5 – 25 MB | — | 4 GB (measured peak ~240–340 MB) | Browser upload or pasted SMILES works comfortably. |
| **100,000** | In-memory | ~10 – 15 MB | ~120 – 250 MB | — | 8 GB (measured peak ~1.2 GB) | Comfortable on a standard laptop. |
| **1,000,000 (1M)** | Out-of-core Parquet | ~100 – 150 MB | ~1.2 – 2.5 GB | ~0.15 – 0.5 GB | **8 – 16 GB** | Load via **local file path** (browser uploads cap at 200 MB); keep **2–4 GB** free temp disk space. |
| **10,000,000 (10M)** | Out-of-core Parquet | ~1.0 – 1.5 GB | ~12 – 25 GB | ~1.5 – 5 GB | **16 – 32 GB** | Load via local file path or run headless CLI; export **CSV** unless downstream tools specifically require SDF; keep **15–40 GB** free SSD space. |
| **100,000,000 (100M, default upper limit)** | Out-of-core Parquet | ~10 – 15 GB | ~120 – 250 GB | ~15 – 50 GB | **32 – 64+ GB** | Run via headless CLI or scripted chunks on fast NVMe storage with **100+ GB** free disk space (and **300+ GB** if writing SDF). Avoid materializing into RAM and avoid O(n²) ops. |

**Important limits & tips for large runs:**
- **Browser upload vs. local path:** Streamlit browser uploads are capped at **200 MB**. For anything larger (or above ~500k rows), paste the **local file path** in Setup & Run or use the headless CLI (`molforge-cli` / `python -m rdkitai.cli`).
- **SDF vs. CSV at scale:** 2D SDF files are roughly **12–20× larger** than CSV and take much longer to write because RDKit generates 2D coordinates and connection tables per molecule. For multi-million-row libraries, export **CSV** (and optionally filter down to hits before exporting SDF).
- **Disk space for temp files:** Out-of-core Parquet generations (plus optional undo spill cache, capped by `undo_cache_max_gb = 5.0` by default) and on-demand download files write to your system temp directory (`TEMP`/`TMP`). Ensure your temp drive has room for both the working store and the exported file.
- **Operation-specific caps:** Butina clustering (`cluster_butina`) is O(n²) and capped at `cluster_max_rows = 5,000` by default. Similarity search above `250,000` rows benefits from installing the optional `[fpsim2]` extra (`pip install -e ".[fpsim2]"`). Oversized molecules above `max_molecule_atoms = 2,000` are logged as failures rather than risking a C++ stack overflow.

---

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
