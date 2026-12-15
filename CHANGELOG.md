# Changelog

All notable changes to RDKitAI. The format follows Keep a Changelog; versions
follow semantic versioning. Beta releases use the `rc` suffix.

## [Unreleased]

### Added

- **Simplified Streamlit workbench**: one sidebar **Options** panel with top
  navigation; structures and graphs directly beneath the upload panel; one-row,
  multi-row and all-row structure selection; a live digital `HH:MM:SS` run clock
  with an animated flask; a large transparent MolForge page background; and
  lazy CSV/SDF downloads restored both under results and Pipeline & Export.

- **Reproducible portable Windows build**: `win_dist/MolForge.spec` and
  `win_dist/build_onefolder.ps1` rebuild the no-install one-folder bundle
  (PyInstaller onedir) from `src/rdkitai/__main__.py`. The bundle carries the
  engine data and `rdkitai/assets`, Streamlit's own static files and
  `.streamlit/config.toml`, and copies `build_info.json` (a real git SHA, built
  under `SOURCE_DATE_EPOCH`) next to the exe. Launching the exe with no
  arguments opens the workbench; `molforge-cli pool-smoke` self-checks the frozen
  process pool.

- **DataWarrior-style GUI** (plan-gui G0–G7): multi-view main area (table,
  structure grid, scatter/histogram/box), live filters with *Commit to
  pipeline*, Tools and Pipeline panels, light/dark theme, paged settings,
  and the PyMolAI-ported Assistant dock. CPU-only; no GPU required.
- **Reproducible exploration**: shared filter mask functions
  (`engine/view_filters.py`) back both the live filter panel and the committed
  `filter_*` ops, so committed pipelines replay byte-identically. New ops:
  `filter_category`, `filter_text`, `filter_keys`, plus `invert`/`keep_missing`
  on `filter_numeric_range`.
- **RunController** with multi-op sequences, undo-to-here, and source tagging
  (tools / commit / ai) for the pipeline panel.
- **Cost estimates** (`engine/cost.py`) from the performance baseline, shown in
  the Tools panel before long runs.
- **View templates**: `Session.ui_state` round-trips view/filter layout with
  the session file.
- **Workbench exposes the whole registry.** The sidebar now splits operations
  into **Basic** (the one-click calculation switches) and **Advanced** (every
  other registered op, rendered from its own JSON schema with grouped, typed
  parameter widgets and an add-to-run-queue flow), plus an **All operations**
  browser listing every op with its category, tier and description. A per-step
  **run report** (a new Report tab and downloadable `report.csv` /
  `report.json`) records each op's rows in/out, rows removed, parse failures and
  status, and marks the ops the workbench cannot run (e.g. `merge_datasets`,
  which needs a second input file).
- Operation counts in the docs corrected to the live registry (**95 ops**:
  31 routine / 64 advanced), matching `tests/regression/test_registry_contract.py`.

### Fixed

- **Multi-million-row inputs no longer crash the workbench.** Files above
  `config.max_rows` (100,000,000 by default; was 1,000,000) produced a raw
  `RowLimitExceededError` traceback. The run now shows an actionable message,
  and an explicit, default-off **Allow inputs above the N-row limit** toggle
  under Options passes `override_max_rows=True` to the SMILES/SDF/CSV readers.
  Out-of-core results are no longer materialised for display: structures,
  sampled graphs and the table use a bounded preview, and CSV/SDF downloads
  stream the full store to temporary files returned as handles.

- **Uploaded SDF files now use the molecular reader** instead of being parsed as
  SMILES text. Pipeline & Export also keeps CSV/SDF downloads available when no
  optional calculation operations were selected.

- **`.smi` molecule names were glued onto the SMILES string.** `CCO ethanol`
  was stored as the SMILES, so the identifier could not be used, two records of
  the same molecule compared unequal (`dedupe` kept both), and the exported
  structure text was invalid downstream. Names now land in a `Name` column
  (space- or tab-separated) and `write_smiles` writes them back.
- **`compute_properties` overwrote the SMILES column.** Unparseable rows lost
  their structure entirely (set to `None`) and every row was silently
  canonicalised, which also broke the recorded digest of columns derived
  before the op. The op now only emits property columns;
  `compute_canonicalsmiles` remains the explicit canonicalisation step.
- **Excel/legacy CSV encoding.** A cp1252 file (Excel's default on a Western
  Windows locale) failed to decode and produced a 0-row dataset; it is now
  retried as cp1252 with a warning instead of being dropped.
- **Tertiary aliphatic amines were invisible to `compute_logd`.** The pKa rule
  required an N-H, so amitriptyline, haloperidol, imipramine, chlorpromazine,
  nicotine and morphine were treated as neutral and logD7.4 came out equal to
  logP (1-2.5 log units too high). A tertiary-amine rule was added.
- **AI planning materialised an out-of-core dataset.** `build_context` read
  `dataset.df`, so asking the assistant a question about a 250k+ row library
  pulled the whole store into RAM and switched it back to in-memory mode.
  Aggregates are now streamed chunk by chunk.
- **CLI failure paths.** A missing or unreadable input printed a traceback
  (`.smi`) or reported "Converted ... (0 rows)" and exited 0 (`.csv`); an input
  where every row failed also exited 0 and wrote an empty output file. Errors
  are now one line and exit 1, and nothing is written when no row loaded.
- **Egress detector missed halogenated SMILES.** `ClCCl`, `BrCCBr`, `CCl` and
  `CCBr` were not recognised as structures under the strict tier because
  two-letter element symbols were not tokenised. The detector now parses
  element symbols (two-letter first).
- **Release gate could not pass.** `scripts/check_release_bundle.py` looked for
  bundled docs only at the bundle root, but PyInstaller 6 ships `datas` under
  `_internal/`; it now accepts both layouts. The PyInstaller spec and
  `build_onefolder.ps1` no longer hardcode a local Convertia path: the
  bundle is built without Convertia (about 500 MB smaller) unless
  `CONVERTIA_PATH` is set.
- **Bare `pytest` ran the nightly set.** The default run included the 100k-row
  baseline recorder (which rewrites `tests/performance/baseline.json`) and the
  soak/500k tests: about 50 minutes. `slow` and `perf` are now excluded by
  default; CI and the nightly job pass an explicit `-m` expression.

### Fixed - second QA pass (behaviour changes)

- **Egress false positives.** `Compound-42`, `Caspase-3`, `SARS-CoV-2`,
  `SnCl4`, `IC50 12 nM` and abbreviations such as `CNS`/`BBB` were reported as
  structures and blocked every prompt containing them. A hyphenated token now
  needs element-symbol letters (not just a capital C), carbon is read from the
  element tokens rather than any "C" character, and the assay/abbreviation
  denylist grew. Every SMILES fixture, including the halogenated skeletons, is
  still detected.
- **logD pKa coverage** (pinned values regenerated deliberately):
  - caffeine/theophylline: the purine-2,6-dione imine N is scored at 1.0, not
    the isolated-imidazole 7.0 (logD7.4 -1.03 instead of -1.17; caffeine is
    neutral at pH 7.4);
  - warfarin: the 4-hydroxycoumarin enol is an acid (4.8), logD7.4 1.01
    instead of 3.61;
  - metformin: the biguanide is one site (12.4) instead of none, and amidine /
    guanidine groups are consumed whole so one group is never counted twice;
  - amidine/guanidine rules now precede the generic amine rules, so a
    benzamidine is 12.5 rather than 9.8.
  `CHEMISTRY_POLICY.md` documents the covered environments and where the ±1
  envelope does not hold.
- **CSV/TSV formula injection.** Text cells starting with `=`, `+`, `@`, tab or
  carriage return (or a non-numeric `-`) are prefixed with `'` on write, so a
  compound name is not executed when the export is opened in Excel or
  LibreOffice. Numbers and plain negative values are untouched;
  `guard_formulas=False` opts out.
- **Structure export from the GUI.** The File menu now offers `Export SDF…`,
  `Export SMILES…` (with the `Name` column) and `Export CDXML…`, matching the
  formats the README promised. The CLI `convert` writes `.cdxml` and
  single-row `.mol`.
- **Contact sheet shows the compound name** (escaped) above the structure.

### Added - screening scorecard

Every score is computed locally from RDKit descriptors plus a published rule
table. No model file, no network, no new dependency.

- `compute_sa_score` — Ertl synthetic accessibility (1 easy – 10 hard), read from
  the copy RDKit ships in `Contrib/SA_Score`; the PyInstaller spec now ships that
  directory so the frozen build has it too.
- `compute_cns_mpo` — Wager 2010 CNS-MPO desirability sum (0-6, pass at >= 4),
  reusing the recorded `LogD_pH7.4` column when present.
- `compute_bbb_score` — Gupta 2019 BBB score (0-6).
- `compute_cns_profile` — `CNS+` only when both thresholds pass.
- `compute_chem_class` — Ro5 / bRo5 / PROTAC / NP_like / Other plus the docking
  confidence weight that class implies. The natural-product rule now requires at
  least 12 heavy atoms, so ethanol is not "NP-like".
- `flag_structural_alerts` — reports which rule sets fire (PAINS included, via
  the FilterCatalog) without removing a row. `filter_<rule_set>` is still how you
  remove them.
- `compute_compound_grade` — A–D multi-criteria grade with the reason written
  beside it, plus `Solubility_Class` from the closed-form Delaney ESOL equation.
  Deliberately no ML ADMET model: a grade must be recomputable from the
  structure alone.
- Preset **`screen-v1`** (menu: *Screen*) chains all of it, row-preserving, and a
  bundle can now be exported as a short `results.csv` plus the full
  `results_full.csv` audit table.

### Added - docking support (no docking engine)

- `assess_docking_readiness` — per molecule: salts, size, undefined
  stereocentres, and an optional ETKDG embed that proves a pose can be built.
- `import_docking_scores` — reads AutoDock Vina PDBQT output, Glide CSV or any
  table with an id and a score column, joins it by ligand identifier and reports
  **both** sides of a partial match (unmatched rows, unused scores). The `path`
  parameter is UI-only: `ai/safety.py` rejects any plan carrying it.
- `compute_composite_score` — weighted blend of the docking rank and the
  pre-docking grade/QED, with `hidden_gem` and `grade_dock_conflict` flags.
- File menu: **Import docking scores…** and **Export 3D SDF…**; `rdkitai convert`
  and `rdkitai properties` gained `--gen3d`.

### Fixed - pipeline export coverage

`ARCHITECTURE.md` claimed 2 operations lacked a standalone `pipeline.py`
emitter; the measured number was 44 of 82 (22 descriptors, all 12 industrial rule
sets, the search/cluster/scaffold ops). All of them now emit, and a new test
walks the whole registry so the claim cannot rot again:

- **95 operations, 92 export.** The ones that refuse say why: `merge_datasets`
  (a second input file), `import_docking_scores` and `compute_composite_score`
  (the scores live in a docking file), and `filter_numeric_range` when it has
  neither `min` nor `max`.
- The emitted logD block now carries the purine-dione override and the
  whole-group pKa consumption, so a replayed caffeine or metformin matches the
  engine instead of drifting by up to 11 log units.

## [1.0.0rc1] - 2026-11-21

First beta. Everything below is verified by the test gate in
`.github/workflows/ci.yml` (Windows + Ubuntu, Python 3.12) and the nightly soak.

### Added - chemistry correctness (Phase 1)

- Native RDKit descriptors replacing the Convertia-backed property set: the
  shared property block plus 39 individual descriptor operations.
- Rule-based `compute_logd` (logD at one or more pH values) with a versioned
  pKa rule table, permanent-charge detection, `missing_pka` handling, a
  zwitterion-dominance flag and an optional finite `ion_logp_penalty`.
- Salt table and standardization order pinned by regression tests: `Cleanup` ->
  SaltRemover -> LargestFragmentChooser -> no-organic guard -> `Uncharger`.
  `inorganic_only` and `mixture:N` rows are flagged, never silently rewritten.

### Added - scale and stability (Phases 2, 6, 7)

- Chunked execution with a deterministic `n_jobs=1` default and byte-identical
  columns between `n_jobs=1` and `n_jobs=8` (I3).
- Out-of-core store: above `in_memory_row_limit` (250 000) rows move to
  append-only Parquet generations with row-id selections, column projection and
  stable sorts. Streaming ingest with progress, a chunked SDF writer, and
  guardrails (`config.max_rows`, `thumbnails_max_rows`).
- Scale search: FPSim2 CPU index above `index_row_threshold`, optional CUDA
  backend, capability probe recorded in history, explicit fallback message when
  no device is available.
- Transactional operations: an operation that raises or is cancelled leaves the
  dataset byte-identical (I14), with a uniform per-row failure report
  (`*.failures.csv`).
- Column lineage: derived columns record a SMILES digest and are flagged stale
  (grid badge + export warning) after a molecule transform, or recomputed when
  `lineage_on_transform = "recompute"`.

### Added - no-code GUI (Phases 3, 4, 5)

- Presets (`clean-v1`, `triage-v1`, `analog-v1`) that expand to explicit
  operations before running, plus operation packs and tiers.
- Structure column and gallery dock with a bounded thumbnail service, LRU cache
  and stale-result discarding; lazy grid reads for out-of-core datasets.
- Result bundle: `results.sdf` with 2D coordinates and properties, `results.csv`
  and an HTML contact sheet. Session save/replay from `project.json`.
- AI planner with a plan preview, approval, cancellation and an audit record per
  call; the app is fully usable with no API key.

### Added - beta readiness (Phase 8)

- **Golden chemistry baseline** (`tests/regression/test_golden.py`,
  `tests/regression/baseline.json`): 20 reference molecules pinned for
  descriptors, logD at two pH values, fingerprint bit hashes for every core
  spec, the salt table, R-group output and preset expansion. Regenerate only
  with `scripts/make_chemistry_baseline.py`.
- **Standalone pipeline emitters** for `compute_logd` and
  `compute_murckoscaffold`, so `triage-v1` and `analog-v1` exports replay
  outside the app. Unparseable input rows are dropped exactly as the loader
  drops them, and numeric columns keep the engine's formatting.
- **Fuzz/malformed suite** (`tests/unit/test_malformed.py`): truncated SDF,
  invalid SMILES, empty files, UTF-8 BOM, UTF-16, CRLF, a 10 MB line, a
  10 000-atom molecule, NaN-only columns and a CSV without a SMILES column.
- **Molecule size guardrail** (`config.max_molecule_atoms`, default 2 000).
  RDKit's SMILES writer recurses per atom; a multi-thousand-atom chain used to
  overflow the C++ stack and kill the process. Oversized molecules are now
  recorded as load/op failures with a reason.
- **Load failures are surfaced**: the window status bar reports how many rows
  failed to parse, the CLI warns on stderr, and a CSV without a SMILES column
  fails closed instead of loading a structureless dataset.
- **BOM/encoding detection** for SMILES and CSV input.
- **`rdkitai diagnostics`**: a support bundle with versions, capabilities,
  sanitised configuration, the last 500 log lines and op timings. It contains
  no structures; `tests/unit/test_diagnostics_no_structures.py` enforces that.
- **Reproducible builds**: committed `uv.lock`, RDKit pinned exactly
  (`==2026.9.1`), and a deterministic `build_info.json` written by
  `scripts/write_build_info.py` from `SOURCE_DATE_EPOCH`/the commit date.
- **Cross-platform CI**: Windows and Ubuntu, Python 3.12, `PYTHONHASHSEED=0`,
  `QT_QPA_PLATFORM=offscreen`, PR gate vs nightly full suite,
  `win_dist/build_onefolder.sh` for Linux, and `scripts/headless_smoke.py`
  (load -> clean -> export) as the cross-platform smoke test.
- **Stability soak** (`tests/stability/test_soak.py`): 10 000 sequential ops on
  5 000 rows, 200 filter/sort cycles, 50 loads, with RSS growth < 5 %, no leaked
  threads and no file-handle growth.
- **Notices**: `LICENSE`, a complete third-party notice table (pyarrow, FPSim2,
  PyTables/HDF5, CuPy, ...) and `tests/unit/test_notices.py` asserting every
  runtime dependency has a row.

### Changed

- Version `0.1.0` -> `1.0.0rc1`; RDKit dependency `>=2026.9` -> `==2026.9.1`.
- `compute_logd` with `pka_source="column"` is **not** exportable to a
  standalone `pipeline.py` (the pKa values are not in the input file) and now
  raises a clear `ExportError` instead of silently replaying the rule table.
- CSV reads default to `utf-8-sig`, so an Excel-exported file keeps its header.

### Known limitations

- GATE 1-5 are human sign-offs; `results.sdf` depiction checks, a clean-VM ZIP
  install and GPU validation still need a person with the right hardware.
- The exported `pipeline.py` reproduces chemistry but not the two engine-side
  audit columns `_rdkitai_salt_flag` and `_rdkitai_removed_fragments`.
- Depictions are generated at export time; 3D coordinates are not produced.
