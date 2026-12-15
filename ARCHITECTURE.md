# MolForge — Architecture

This document describes how MolForge is built: its layers, the contracts between
them, and the decisions behind them. It describes the code in the working tree,
not an aspirational roadmap. Where the implementation is incomplete, the gap is
stated (see §12 Known gaps).

Design decisions (D1–D7, §13) and invariants (I3, I7, I10, I14, I16, I17) are
referenced by ID throughout the codebase and tests.

---

## 1. Principles

| Principle | Meaning | Where it lives |
|---|---|---|
| **The LLM plans; it never touches data** | The model emits a JSON plan of registered operation names. RDKit executes locally. | `ai/planner.py`, `ai/safety.py`, `engine/registry.py` |
| **Structures never leave the machine (Strict)** | Only schema (column names, row counts, aggregates) may be sent to a provider. | `privacy/`, `ai/planner.py` |
| **Fail closed** | An unknown op, a bad parameter, or an egress violation stops the run before it starts. | `registry.execute`, `safety.validate_plan`, `egress_filter` |
| **Every operation is recorded** | Each executed op is appended to the dataset history with its resolved parameters, so a session can be replayed and exported. | `engine/dataset.py`, `registry.execute` |
| **Failures are counted, never dropped** | Row-preserving transforms satisfy `n_input == n_output + n_failed`; filters record why each row was removed. | `engine/ops_*.py`, `Dataset.filter_with_report` |
| **The UI never runs RDKit on the render thread** | The Streamlit app calls the engine through the operation registry; long jobs run in the engine's process pool. | `app.py`, `engine/executor.py` |

---

## 2. Layered view

```
┌──────────────────────────────────────────────────────────────────────┐
│ UI (Streamlit)          app.py    on/off calculation switches,        │
│                                  structure + graphs, results table    │
├──────────────────────────────────────────────────────────────────────┤
│ AI planner (optional)   ai/      providers → planner → safety/schema │
│                                  egress counter, opt-in by API key    │
├──────────────────────────────────────────────────────────────────────┤
│ Project / export        project/ pipeline.py, notebook, pytest,      │
│                                  config I/O (JSON/YAML/TOML), SKILL  │
├──────────────────────────────────────────────────────────────────────┤
│ Engine                  engine/  Dataset · registry · ops_* ·        │
│                                  presets · packs · executor · fp/ io │
├──────────────────────────────────────────────────────────────────────┤
│ Privacy (cross-cutting) privacy/ tiers · redaction · egress · audit  │
├──────────────────────────────────────────────────────────────────────┤
│ Core                    core/    config · paths · logging · usage    │
└──────────────────────────────────────────────────────────────────────┘
```

Dependencies point **downward**. `engine/`, `privacy/`, and `core/` do not import
from `ai/` or `project/` (checked by `tests/unit/test_import_layers.py`). Both
`app.py` (the Streamlit UI) and `cli.py` (the headless entry point) sit on top of
the engine, project, and core layers.

---

## 3. Module map

| Package | Responsibility | Key modules |
|---|---|---|
| `core/` | Persisted configuration, paths, logging, opt-in usage telemetry | `config.py`, `paths.py`, `logging_setup.py`, `usage.py`, `constants.py` |
| `privacy/` | Privacy tiers, structure detection, egress filtering, audit log | `policy.py`, `redaction.py`, `egress_filter.py`, `audit_log.py` |
| `engine/` | Data model, chemistry operations, I/O, parallel execution | see §4 |
| `engine/` (scale) | Out-of-core store, chunked ingest/export | `store.py`, `io_*.py` streaming forms |
| `engine/fp/` | Fingerprint spec, CSR sidecar store, capability probe, routing, CPU/FPSim2/CUDA backends | `spec.py`, `store.py`, `capabilities.py`, `routing.py`, `backends/rdkit_cpu.py`, `backends/fpsim2_cpu.py`, `backends/fpsim2_cuda.py` |
| `engine/data/` | Packaged data: 12 SMARTS rule sets, 4 preset YAMLs | `filters/*.smarts`, `presets/*.yaml` |
| `engine/` (scorecard) | Screening scores, chemical class, compound grade, docking import | `scorecard.py`, `ops_scorecard.py`, `docking.py`, `ops_docking.py` |
| `project/` | Reproducible export and project files | `script_export.py`, `emit_common.py`, `emit_scorecard.py`, `emit_search.py`, `export_profiles.py`, `notebook_export.py`, `test_export.py`, `config_io.py`, `scaffold.py`, `skill_writer.py` |
| `ai/` | Provider registry, key storage, planner, plan validation, egress counter | `providers.py`, `key_store.py`, `planner.py`, `safety.py`, `schemas.py`, `doom_loop_detector.py`, `egress.py` |
| `app.py` | Streamlit workbench (the UI) | on/off calculation switches, structure + property display, Plotly graphs, results table, credit footer |
| `cli.py` | Headless entry point | `convert`, `properties`, `gui` (starts Streamlit), `usage --report` |
| `__main__.py` | `python -m rdkitai` wrapper; calls `freeze_support()` | — |

---

## 4. The engine

### 4.1 Dataset (`engine/dataset.py`)

`Dataset` wraps a `pandas.DataFrame` and is the unit of work everywhere.

- **SMILES is the source of truth.** RDKit `Mol` objects are derived and held in a
  bounded LRU cache (`engine/molecules.py`, `mol_cache_size`). A `Dataset` never
  stores a `list[Mol]`, which keeps memory flat for large libraries (D5).
- **Stable row identity.** `row_ids` follow rows through filter, sort, and merge,
  so the gallery and undo refer to molecules without an index that shifts.
- **Append-only history.** Each mutation appends an `Operation(name, params,
  n_before, n_after, input_params)`. `input_params` holds the validated,
  caller-supplied values, kept separate from output metadata so a plan can be
  replayed exactly (invariant I7).
- **Identity.** Each dataset has a `uid`. Changing molecules invalidates its
  fingerprint sidecar entries.
- **Mutators return `self`** and mutate in place. `copy()` is a deep copy with an
  independent DataFrame, row ids, and history.
- **Lineage on derived columns.** Every engine-computed column stores
  `{dataset_uid, smiles_hash, op, params, stale}`. A molecule transform either
  marks dependent columns stale (`config.lineage_on_transform="invalidate"`,
  default) or re-runs their recorded op (`"recompute"`). Filters and sorts keep
  the lineage valid; `verify_lineage()` also detects a direct `df` mutation.
- **Snapshots** `(df, row_ids, history, provenance)` back undo and are sized by
  `engine/snapshots.py`. Lineage travels inside the provenance element, so the
  tuple shape is unchanged.

### 4.2 Operation registry (`engine/registry.py`)

The registry is the **only** set of tools a model may select from. Each operation
is an immutable `Op`:

| Field | Purpose |
|---|---|
| `name` | Unique key, e.g. `compute_mw` |
| `schema` | JSON Schema (Draft 2020-12) for parameters, with per-parameter metadata under `x-rdkitai` |
| `handler` | `Callable[[Dataset, dict], Dataset]` |
| `docstring` | Shown to the user and to the planner |
| `tier` | `routine` (one-click; in the planner's context) or `advanced` (needs explicit user intent) |
| `output` | `frame` (writes columns), `sidecar` (artifacts such as fingerprints; never the DataFrame), or `new_dataset` |
| `row_producing` | `True` when output rows differ from input rows (I16). Set only on `merge_datasets` and `rgroup_decompose` |
| `category` | `standardize`, `descriptors`, `filter`, `search`, `transform` |

**Execution path**, `REGISTRY.execute(name, dataset, params)`:

1. Validate `params` against the JSON schema. A failure raises `ParamValidationError`.
2. Capture `rows_in = len(dataset)` before the handler runs.
3. Run the handler through `engine/transaction.py:run_atomic()`: it executes on a
   clone and adopts the clone only on a normal return. An exception or
   `CancelledError` leaves the caller's DataFrame, row ids, history, columns and
   lineage unchanged (I14).
4. Stamp new history entries with `input_params`.
5. Write the opt-in usage event (names and timings only).

Failures are recorded uniformly as `{row_id, smiles, stage, reason, op}` —
capped at 5 000 per history entry with full counts — and can be exported with
`Dataset.export_failures()` / **File → Export failures…**.

**Contract.** `OpRegistry.validate_schemas()` checks every op:

- a tier and an output kind are declared;
- every numeric parameter declares `minimum` and `maximum`;
- every required parameter has a default or is `advanced`;
- a routine op exposes at most four routine parameters;
- engine-derived columns use the reserved prefix `_rdkitai_`.

`tests/regression/test_registry_contract.py` runs this over the whole registry.

### 4.3 Operation families

The live registry holds **95 operations**, counted by category:

| Category | Ops | Examples |
|---|---|---|
| `standardize` | 5 | sanitize, strip salts, neutralize, canonical tautomer, strip stereo |
| `descriptors` | 42 | 12 core descriptors (incl. `compute_logd`), extended descriptors, `compute_properties` |
| `filter` | 20 | Lipinski, Veber, PAINS, `filter_valid`, numeric range, category/text/keys, similarity, substructure, the 12 rule sets |
| `search` | 10 | substructure match, similarity search, MCS, clustering, diversity pick, fingerprints and similarity matrix (both sidecar) |
| `scorecard` | 7 | SA score, CNS-MPO, BBB score, CNS profile, chemical class, structural alerts, compound grade |
| `docking` | 3 | docking readiness, docking score import, composite score |
| `transform` | 8 | dedupe (configurable key), sort, column add/drop/rename, `merge_datasets`, `rgroup_decompose` |

Categories group ops for the UI and planner; they do not map one-to-one onto
source files. Several `ops_*` modules register ops in more than one category (for
example, `ops_scaffold.py` registers both `descriptors` and `transform` ops).
Per-file counts are therefore not given here.

Notes on specific ops:

- Standardization failures are recorded per row.
- `compute_logd` and the other descriptors run through the chunked executor on SMILES chunks.
- Butina clustering is capped at `cluster_max_rows` (default 5 000) because it is O(n²).
- The scorecard ops (`engine/scorecard.py`, `engine/ops_scorecard.py`) compute
  everything from RDKit descriptors and the published rule tables — no model
  file, no network. The pKa inputs come from `engine/logd.py`, so logD and the
  CNS scores can never disagree about where a molecule ionises.
- `import_docking_scores` is the only op that takes a file path. `path` is a
  UI-only parameter: `ai/safety.py` rejects any plan that carries it, so docking
  data can only be attached deliberately, never by a model.

Registration happens at import: `engine/__init__.py` imports each `ops_*` module and
calls its `register()`.

### 4.4 Presets (`engine/presets.py`, `engine/data/presets/`)

A preset is a **description**, not an execution shortcut. `resolve()` expands it to
an explicit list of `(op, params)` before anything runs:

- every schema default is filled in;
- `$name` placeholders are substituted from the preset's declared inputs;
- nested presets are expanded, and a cycle raises `PresetError`;
- a row-producing op, an unknown parameter, or a step that fails schema
  validation aborts the **whole** preset before the first op executes.

`run_preset()` attaches `preset`, `preset_version`, and `resolved_ops` to the first
history entry. The export pipeline therefore replays the expanded ops and never
sees a `preset` op (D4).

| Preset | Steps |
|---|---|
| `clean-v1` | sanitize → strip salts → filter_valid → dedupe |
| `triage-v1` | `clean-v1` → 12 core descriptors → Lipinski → Veber → PAINS |
| `screen-v1` | `clean-v1` → 9 core descriptors → SA score → logD → CNS-MPO → BBB → CNS profile → chemical class → structural alerts → compound grade → docking readiness |
| `analog-v1` | `clean-v1` → ECFP4-2048 fingerprint → similarity search → filter (threshold 0.7) → sort |

`screen-v1` is entirely row-preserving: a scorecard annotates a library, it never
drops from it. Filtering on the resulting columns is a separate, explicit step.

### 4.5 Packs (`engine/packs.py`)

Named groups used for introspection and planning: `core`, `extended`,
`fingerprints` (`ECFP4-2048`), `core_filters`, `extended_filters`. Every member
must resolve to a registered op or a fingerprint spec.
`tests/regression/test_packs.py` checks this.

### 4.6 Execution and cancellation (`engine/executor.py`)

`map_chunks(items, fn, chunk_size, n_jobs, progress, cancel)` is the path for bulk
work. It guarantees:

- results come back **in input order**;
- `n_jobs=1` and `n_jobs=N` give the same results (I3);
- cancellation is checked between chunks, so latency is bounded by `chunk_size`;
- workers receive **SMILES**, never `Mol` objects, so nothing RDKit-specific
  crosses a process boundary;
- a non-picklable worker falls back to threads, with a logged warning.

`n_jobs` defaults to 1. The GUI may raise it explicitly.

### 4.7 Fingerprints (`engine/fp/`)

- `FingerprintSpec` is a versioned, hashable description. `ECFP4-2048` is Morgan,
  radius 2, 2048 bits.
- `FingerprintStore` holds CSR sidecar vectors keyed by `(dataset_uid, spec_hash)`.
  Vectors never enter DataFrame cells (D7).
- Backends: `rdkit_cpu.py` (Always available), `fpsim2_cpu.py` (optional extra)
  and `fpsim2_cuda.py` (optional extra). `capabilities.py` probes the machine and
  `routing.py` picks a backend with a recorded reason.
- **Routing rule (P7.1):** FPSim2 indexes binary, folded, fixed-length
  fingerprints only — `morgan`, `rdkit`, `atompair`, `torsion` — and is used only
  above `config.index_row_threshold` (250 000). Count, sparse, feature and
  MACCS-167 queries use brute force with the reason recorded in history. There
  is no correctness difference, only speed.
- A CUDA request on a machine without a usable device returns the CPU backend
  with an explicit `"GPU requested, fell back to CPU: …"` reason (P7.3).

### 4.8 Out-of-core store (`engine/store.py`, P6.1–P6.4)

Above `config.in_memory_row_limit` (250 000 rows) a load writes chunked Parquet
instead of a DataFrame, and `Dataset` keeps a `ChunkStore` handle instead of rows.

- **Append-only generations.** A store mutation (select, add/drop/rename a
  column, external sort) writes a new `manifest.json` that reuses the existing
  column files and records an int64 row selection. Nothing is rewritten, so an
  undo snapshot is a manifest reference rather than a frame copy.
- **Column projection.** `Dataset.column(name)` and the sort read only the
  columns they need; a filter stores a selection (8 bytes per kept row), never a
  duplicated frame.
- **Streaming.** `Dataset.iter_chunks()` / `iter_rows()` are the streaming API.
  `write_csv`, `write_sdf`, `write_smiles` and the HTML contact sheet consume
  them, so an export never materialises the library.
- **The materialising accessors are explicit.** `Dataset.df` and `Dataset.mols`
  load the store into memory once and record a warning in `Dataset.warnings`;
  code that must stay streaming uses `iter_chunks`/`column`/`smiles_at`.
- **Guardrails.** `config.max_rows` is enforced at load (`RowLimitExceededError`).
  The workbench surfaces a friendly error and exposes an explicit, default-off
  **Large libraries → Allow inputs above the N-row limit** toggle; enabling it
  passes `override_max_rows=True` to the SMILES/SDF/CSV readers. Above
  `config.thumbnails_max_rows` the grid shows a banner explaining that structure
  previews are off. Out-of-core results are never materialised for the UI: a
  bounded preview (50 000 rows) feeds structures, sampled graphs (5 000 points)
  and a 5 000-row table, while CSV/SDF downloads stream the full store to
  temporary files returned as handles.

### 4.9 I/O (`engine/io_*.py`, `engine/sniffer.py`)

| Format | Module | Notes |
|---|---|---|
| `.smi`, `.txt` (SMILES list) | `io_molecular.py` | `.txt` is classified by content (`sniffer.py`), never by extension alone |
| `.mol`, `.sdf` | `io_molecular.py` | |
| `.csv`, `.tsv` | `io_tabular.py` | SMILES column chosen explicitly |
| `.cdxml` | `io_chemdraw.py` | Native RDKit; no extra dependencies |
| `.cdx` (binary) | `io_chemdraw.py` | Optional, via the Convertia bridge and OpenBabel |
| SVG / PNG | `io_render.py` | Depictions are views of `(SMILES, spec)`, never stored in the frame (D3) |

---

## 5. Privacy

### 5.1 Tiers (`privacy/policy.py`, `core/constants.py`)

`PrivacyTier` values are `strict`, `redacted`, and `local_only`.

| Tier | What may reach a provider | Default |
|---|---|---|
| `strict` | Column names, row count, numeric aggregates, operation names | **Yes** |
| `redacted` | Murcko scaffolds only, with per-request approval | No |
| `local_only` | Nothing leaves the machine | No |

### 5.2 Enforcement, in order

1. **Schema-only context.** `build_context()` drops structural columns (SMILES,
   InChI, SDF, SVG, and others) and sends aggregates only for non-structural
   numeric columns.
2. **Egress filter** (`privacy/egress_filter.py`). Every outbound payload goes
   through `sanitize_payload(payload, tier)`. It is fail-closed: on a violation it
   raises `EgressViolation` and no request is made. `planner.py` is the only
   production caller today.
3. **Zero-data-retention routing.** For OpenRouter, requests set ZDR headers. Under
   Strict, the planner refuses a response routed to a training-capable endpoint
   (`ZdrViolation`).
4. **Plan validation before execution** (`ai/safety.py`, §6).
5. **Keys** live in the OS keyring (`ai/key_store.py`), never in config files,
   logs, or the audit trail.

### 5.3 Audit log

`privacy/audit_log.py` writes append-only JSONL to
`~/.rdkitai/audit/egress_audit.jsonl`, with key redaction. Every egress writes one
record: `ai/path.py` (`plan_and_record`) calls `log_event` with the provider,
model, tier, byte count, and step count — never a SMILES. A test asserts the
record contains no structure.

### 5.4 Local telemetry (`core/usage.py`, P3.5)

Opt-in (`usage_telemetry`, default off). Each op appends
`{ts, op, dataset_rows, params_changed, duration_ms, cancelled}` to
`~/.rdkitai/usage.jsonl`. Only **parameter names** are recorded, never values, so no
structure can be written. A test asserts the module has no network imports.

---

## 6. AI planner (`ai/`)

```
user prompt
   │
   ▼
build_context(dataset, tier)          routine op names only; schema-only columns
   │
   ▼
Planner.plan()
   ├─ sanitize_payload(payload, tier)     EgressViolation ⇒ never sent
   ├─ provider.chat.completions.create    OpenAI-compatible; ZDR headers
   ├─ _check_zdr(response)
   ├─ parse JSON (strip code fences)
   ├─ validate_plan_json(plan)            shape
   └─ validate_plan(plan, user_text)      semantics (table below)
   │
   ▼
plan returned to caller — nothing has executed yet
```

`validate_plan` runs before any step executes:

| Check | Rule |
|---|---|
| Length | At most `MAX_COMMANDS = 10` steps |
| Known op | Name must be in the registry |
| Tier | An `advanced` op is rejected unless the user's own text names it |
| Unknown parameter | Rejected (never silently ignored) |
| Missing required parameter | Rejected unless the parameter has a default |
| **I17** path / object | Parameter keys such as `path`, `salt_list`, `dataset` are rejected, and so are path-like values (absolute paths, `~/`, `../`, file suffixes) |
| **I17** bounds | Numeric values outside `minimum`/`maximum` are rejected |

I17 checks run first, so a path or object key gets its specific security message.

**Status.** The planner and validator are reachable through `ai/path.py`
(`plan_and_record`): prompt → planner → validated plan of registry ops, with
`DoomLoopDetector` guarding repeats and one audit record per call. With no API
key the app remains fully usable without AI. The Streamlit workbench does not
(yet) expose a chat panel; the planner is driven by the CLI and scripts.

---

## 7. The Streamlit workbench (`app.py`)

The UI is a single Streamlit script, `src/rdkitai/app.py`. Start it with
`rdkitai gui` (`cli.py` → `app.launch_app`) or `streamlit run src/rdkitai/app.py`.

- **Top navigation and one options panel**: Setup & Run, Explore, and Pipeline &
  Export stay in the top navigation. The left sidebar contains a single
  **Options** expander with every calculation switch and advanced operation.
- **Library input in the main area**: upload a CSV, SDF, SMILES list
  (`.smi`/`.txt`) or a ChemDraw `.cdxml` plate (read with RDKit's native CDXML
  parser), enter a local path, or paste SMILES.
- **Grouped calculation switches**: every calculation property is an on/off
  `st.toggle`, grouped into Standardization, Physicochemical, Ionization (logD
  at a chosen pH) and Alerts & filters. Each toggle maps to one registered
  engine op, and a run applies exactly the switches that are ON.
- **Results beneath the upload panel**: stat cards, a structure browser with
  *One row*, *Selected rows* and *All rows* modes (paged grids for multiple
  rows), then Plotly histogram and scatter graphs. Table, Report and Audit tabs
  retain the detailed run information. A browser-driven digital `HH:MM:SS`
  clock and animated flask remain live during a run; the final elapsed time is
  recorded in the results heading.
- **Downloads**: CSV and SDF buttons appear both beneath the main results and
  on Pipeline & Export, together with the CSV/JSON run report. Files are
  generated lazily on the first download into a per-session temporary directory
  and returned as file handles, so a multi-million-row export streams instead of
  loading one large bytes object. Writers are `io_tabular.write_csv` and
  `io_molecular.write_sdf`; SDF carries 2D coordinates and computed properties.
- **Branding**: the large transparent MolForge watermark is embedded as a fixed
  page background; the lockup and mark remain the logo and browser-tab icon.
- **Footer**: displays the MolForge product name and MIT license notice.

Long calculations run in the engine's process pool (`engine/executor.py`); the
registry is the single entry point the UI uses, so nothing runs RDKit outside
the engine.

---

## 8. Configuration and persistence

| Item | Location | Notes |
|---|---|---|
| User config | `~/.rdkitai/config.json` | Loaded by `reload_config()` at CLI start. A malformed file falls back to defaults. |
| API keys | OS keyring | Write-only in the settings dialog |
| Usage telemetry | `~/.rdkitai/usage.jsonl` | Opt-in; names and timings only |
| Audit log | `~/.rdkitai/audit/egress_audit.jsonl` | Implemented; not yet written in normal use (§5.3) |
| Undo spill | `~/.rdkitai/cache/undo/` | Cleared on exit unless `keep_undo_cache` |
| Project files | user-chosen | JSON, YAML, or TOML (`project/config_io.py`) |

Tunables are in `core/config.py`: `n_jobs` (1), `chunk_size` (2 000),
`mol_cache_size` (512), `cluster_max_rows` (5 000), `max_rows` (100 000 000),
`undo_bytes_limit` (2 GB), `undo_cache_max_gb` (5), `privacy_tier` (`strict`),
`lineage_on_transform` (`invalidate`), `in_memory_row_limit` (250 000), `store_chunk_rows` (50 000), `thumbnails_max_rows` (500 000), `index_row_threshold` (250 000), `device` (`auto`), `max_molecule_atoms` (2 000).

---

## 9. Reproducibility and export (`project/`)

A session's history is the single source of truth for export:

- `script_export.py` writes a standalone `pipeline.py` that replays the recorded
  ops, not the preset name.
- `notebook_export.py` writes one notebook cell per operation.
- `test_export.py` writes a pytest file that asserts the result counts.

Invariant I10 (byte-identical CSV from the exported script) is covered by the
integration tests. The LLM is non-deterministic, so the exported script, not the
prompt, is the reproducible artifact.

**Result bundle** (`project/report_export.py`): `export_bundle()` writes
`results.sdf` (2D coordinates computed at export time, wedged stereo, every
non-structural column as an SDF property), `results.csv` (the short results
table), `results_full.csv` (the same rows with the `_rdkitai_*` audit columns
kept), and an HTML contact sheet with depictions and selected properties. The
two CSV profiles come from `project/export_profiles.py`: the split is a
presentation choice, so both files hold the same rows in the same order. Only
`_rdkitai_*` columns are hidden — a column the user added is never dropped.
XLSX-with-images and base64-in-CSV stay off by default. When derived columns are
stale, the HTML, `pipeline.py` and notebook exports carry a warning, and the GUI
asks for confirmation before writing.

**Sessions** (`project/session.py`): `project.json` records `input_path`,
`preset_names`, `resolved_ops`, `fingerprint_specs`, `rdkit_version`, and
`row_count`; replay re-runs the ops and raises `SessionError` if the row count
differs.

**Emitter coverage.** `92 of 95` registered ops have a standalone `pipeline.py`
emitter, asserted by `tests/regression/test_pipeline_emitters.py`, which walks
the whole registry so coverage cannot rot again. The ops below raise
`ExportError`, each with the reason in the message:

| Op | Why it cannot be replayed from one SMILES list |
|---|---|
| `merge_datasets` | the merged library is a second input file |
| `import_docking_scores` | the scores come from an external docking file |
| `compute_composite_score` | it ranks on the imported `Docking_Score` column |
| `filter_numeric_range` | only when it has neither `min` nor `max` (nothing to filter) |

`compute_logd` additionally refuses when the pKa values came from a dataset
column, because those values are not part of the input file.

`clean-v1`, `triage-v1`, `screen-v1` and `analog-v1` all export and replay; the
parity test compares the replayed CSV to the engine column for column. The only
columns the script does not reproduce are the engine-side audit columns
`_rdkitai_salt_flag` and `_rdkitai_removed_fragments`.

---

## 10. Build and distribution

- **Development:** `uv venv .venv --python 3.12`, then `uv pip install -e ".[dev]"`.
- **Lockfile:** `uv.lock` is committed and CI installs with `uv sync --frozen`.
  RDKit is pinned exactly (`rdkit==2026.9.1`) because the golden chemistry
  baseline is recorded against that build.
- **Run the app:** `rdkitai gui` (or `run_rdkitai.bat`) starts the Streamlit
  server and opens <http://localhost:8501>. `--headless` suppresses the browser.
- `scripts/write_build_info.py` writes a **deterministic** `build_info.json`
  (git SHA, commit date, `SOURCE_DATE_EPOCH`, RDKit version and build string);
  `rdkitai diagnostics` reads it when present.
- The base build is CPU-only (D6). CUDA is an optional extra (`[gpu]`).
- **CI:** `.github/workflows/ci.yml` (Windows + Ubuntu, PR gate, ruff, headless
  workbench smoke, golden job) and `.github/workflows/nightly.yml` (full suite
  including `slow`, plus the performance budgets). `scripts/headless_smoke.py`
  drives the real app through Streamlit's `AppTest` harness.

---

## 11. Testing

| Directory | Scope |
|---|---|
| `tests/unit/` | Dataset, I/O, ops, AI, CLI, sniffer, paths, audit log |
| `tests/regression/` | Pinned behaviour: registry contract, presets, packs, plan validation, usage log, executor, filters, salts, fingerprints, Phase 3 fixes |
| `tests/privacy/` | Mandatory privacy: egress, redaction, keys never logged |
| `tests/property/` | Property-based tests (Hypothesis) |
| `tests/stability/` | Frozen process pool, soak/memory/handle-leak (`RDKITAI_SOAK_SCALE`) |
| `tests/performance/` | Benchmark harness (`bench_baseline.py`, committed baseline) |
| `tests/integration/` | Cross-module flows (currently a package stub) |

P8 additions: `tests/regression/test_golden.py` + `baseline.json` (pinned
chemistry, `RDKITAI_UPDATE_BASELINE=1` or `scripts/make_chemistry_baseline.py`
to regenerate), `tests/regression/test_pipeline_emitters.py` (standalone replay
parity for every preset), `tests/unit/test_malformed.py` (fuzz/malformed input),
`tests/unit/test_diagnostics_no_structures.py` (support bundle carries no
structures) and `tests/unit/test_notices.py` (every runtime dependency has a
notice row).

Last default gate (`unit + regression + privacy + property + integration + stability`,
`-m "not slow and not perf and not gpu"`): **1116 passed, 6 skipped, 11 deselected**.

```powershell
.venv\Scripts\python.exe -m pytest
```

---

## 12. Known gaps

Real limitations of the current tree, listed so they are not mistaken for working
features. Everything else in the "Export" row below is closed: 92 of 95 ops emit
a standalone `pipeline.py` (see §9).

| Area | Gap | Status |
|---|---|---|
| Export | `merge_datasets`, `import_docking_scores` and `compute_composite_score` have no `pipeline.py` emitter — each needs an input the SMILES list cannot carry | designed limitation |
| Presentation | Depiction highlighting in the grid is partial | partial |
| Docking | MolForge never docks: it reads a Vina/Glide result file and ranks on it. There is no receptor handling, no box definition and no pose viewer | out of scope |
| Scorecard | The CNS-MPO / BBB scores are *estimates* from rule-derived pKa. They rank molecules; they do not measure permeability, and no ML ADMET model is shipped (deliberately: it would add ~2 GB of torch to the bundle) | out of scope |
| Tests | `test_cluster_leader_500k` is nightly-only (`cluster_leader` is uncapped) | nightly |
| GUI AI chat | The Streamlit workbench does not yet expose an interactive AI chat panel; the planner is driven via Python/scripts | deferred |
| GUI soak | Full-scale soak / idle hour runs via the nightly workflow rather than PR CI | nightly |

---

## 13. Decisions

Locked architectural decisions and their rationale:

| ID | Decision | Rationale |
|---|---|---|
| D1 | scikit-fingerprints is **not** a core dependency; core uses RDKit-native fingerprints and project rule sets. FPSim2 is the scale/GPU layer. | It pins an older RDKit, would add dependencies, and its model download path breaks the local-only contract. |
| D2 | Tiers apply to **parameters** as well as operations. | A routine op can have an advanced parameter set. Tiering by op alone gives a parameter wall and an unusable planner whitelist. |
| D3 | A depiction is a **view**, never data. | Images never enter `Dataset`, history, or an LLM payload. |
| D4 | Presets **expand to explicit ops** before execution. | Export must replay what ran, with resolved values. |
| D5 | **SMILES is the source of truth**; `Mol` objects are derived. | Storing both doubled memory and blocked process-pool parallelism, since Mols are not picklable. |
| D6 | The base build is **CPU-only**; CUDA ships as an optional extra. | Installer size, driver variance, and CI runners without GPUs. |
| D7 | No fingerprint vectors or images in DataFrame cells. | Not queryable at scale, memory-prohibitive, and a structural-leak vector. |





---
## 14. Execution model

The Streamlit server runs the script once per interaction; Streamlit's own session
thread owns the widgets. Chemistry never mutates shared state on the render path:
the app calls the registry, which returns a new (or atomically-committed) `Dataset`.

| Context | Max | Used for | Mutates a live `Dataset`? |
|---|---|---|---|
| Streamlit session thread | 1 per session | widgets, tabs, structure image | no - reads the result frame |
| Compute pool | `gui_n_jobs` (auto = cores - 1) | `map_chunks` chunks for descriptor/scorecard ops | no - SMILES chunks |
| Engine transaction | 1 per `REGISTRY.execute` | one operation on a working copy, adopted on success | yes - atomically (I14) |

Long jobs use the persistent low-priority process pool in `engine/executor.py`;
an operation that fails or is cancelled leaves the dataset unchanged. View state
lives only in `st.session_state`, never in the data.
