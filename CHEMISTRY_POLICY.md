# Chemistry Policy

MolForge is a **computational tool**, not a source of validated chemistry.

- Every computed result is a **hypothesis to confirm experimentally**.
- **Nothing in this project is validated for clinical, diagnostic, or
  regulatory use.**
- If RDKit returns `None` (unparseable input, failed standardization, failed
  descriptor), the failure is recorded — never guessed or silently dropped.
- The `n_input == n_output + n_failed` invariant holds for every operation:
  no molecule may vanish unaccounted for.
- LLM output is non-deterministic. Reproducibility comes from the **exported
  script**, not from re-running a prompt.

## logD and pKa

- `compute_logd` produces a **triage estimate** from a rule-based pKa table
  (±1 log unit typical). It is **never** a measured value and is not
  regulatory-grade.
- Rule-based pKa values are illustrative SMARTS→pKa defaults; supply measured
  pKa via `pka_source=column` for project-critical work.
- The default algorithm uses the closed-form approximation (ionized
  microstates do not partition into octanol). A finite `ion_logp_penalty`
  is available as an advanced option.
- Permanently charged species (quaternary N, sulfonate with no acidic H) are
  flagged `permanent_charge` and produce no logD value.

### What the pKa table covers

The table is ordered: a specific environment is matched before the generic
amine rules, because the first rule to claim an atom wins.

| Environment | pKa |
|---|---|
| Sulfonic acid / phosphonic acid | 1.0 / 2.1 |
| Carboxylic acid / tetrazole | 4.5 / 4.9 |
| 4-hydroxycoumarin enol (warfarin) | 4.8 |
| Sulfonamide / phenol | 9.5 / 10.0 |
| Biguanide (metformin, phenformin) | 12.4 |
| Amidine / N-substituted amidine / guanidine | 12.5 / 12.5 / 13.6 |
| Pyridine-type / imidazole-type aromatic N | 5.2 / 7.0 |
| Purine-2,6-dione imine N (caffeine, theophylline) | 1.0 |
| Primary/secondary amine / tertiary amine / aniline | 9.8 / 9.5 / 4.6 |

One functional group contributes **one** site: the amidine and guanidine rules
consume the whole group, so a biguanide is not counted twice.

### Where the ±1 envelope does not hold

- **Strong bases** (amidine, guanidine, biguanide) and **multiply charged
  species** (arginine, histidine, amoxicillin): the closed form ignores
  ion-pair partitioning, so it can be several log units low. Rows dominated by
  a zwitterion are flagged `zwitterion_dominant`; treat any flagged value as a
  lower-confidence estimate.
- **Aromatic N in fused electron-poor rings** other than the purine-2,6-diones
  above (for example adenine) keep the isolated-imidazole value and are too
  basic.
- The `CLogP` column is RDKit Wildman–Crippen `MolLogP`, not the commercial
  CLogP algorithm; its own deviation from experiment (often 0.5–1 log unit)
  propagates into logD.

## Screening scorecard

The scorecard lives in `engine/scorecard.py`. It is **rule-based throughout**:
there is no ML ADMET model, so every value can be recomputed from the structure
alone on any machine. That is a deliberate trade: an ML hERG or DILI score
predicts better but cannot be audited, retrained locally, or shipped without
adding gigabytes of runtime.

| Column | What it is | Reference | Read it as |
|---|---|---|---|
| `SA_Score` | Ertl synthetic accessibility, 1 (easy) – 10 (hard) | *J. Cheminform.* 2009, 1, 8 | A route-feasibility hint, not an estimated yield. Above 6 the grade takes a penalty. |
| `CNS_MPO` | Sum of six property desirabilities, 0–6 | Wager, *ACS Chem. Neurosci.* 2010, 1, 435 | Favourable at >= 4. The pKa term uses the **most basic** rule-derived centre. |
| `BBB_Score` | Gupta blood–brain-barrier score, 0–6 | *J. Med. Chem.* 2019, 62, 9824 | Favourable at >= 4. Trained on a specific dataset; treat as a ranking aid. |
| `CNS_Profile` | `CNS+` only when **both** thresholds pass | — | Conservative by construction: one score passing is not enough. |
| `ChemClass` / `DockingWeight` | Ro5 / bRo5 / PROTAC / NP_like / Other | internal rules, documented in `engine/scorecard.py` | A bucket, not a taxonomy. `DockingWeight` says how much a pose should move the ranking for that class. |
| `Structural_Alerts` | Which rule sets fire (PAINS via the RDKit FilterCatalog) | rule-set files in `engine/data/filters/` | `flag_structural_alerts` **annotates**; `filter_<rule_set>` is what removes rows. |
| `Solubility_Class` | Delaney ESOL tier from the closed-form equation | *J. Chem. Inf. Comput. Sci.* 2004 | High >= -4, Moderate >= -6, otherwise Poor. ESOL's own error is ~0.75 log units. |
| `Compound_Grade` | A–D, with the reason in `Grade_Rationale` | internal MCDA rules | A triage ordering, not a decision. Every penalty and gate is written out in `GRADE_RULES`. |

Where the scorecard does **not** hold:

- **CNS-MPO and BBB inherit the logD/pKa error above.** Both pKa terms read the
  same rule table as `compute_logd`; a molecule in the "±1 envelope does not
  hold" list gets a CNS score with the same bias, and the 0–6 scale makes a
  1-unit pKa error look like a 0.5-point score shift.
- **`Compound_Grade` is not a toxicity prediction.** The LSSR rubric it derives
  from used ML hERG and DILI probabilities; those are absent here, so the grade
  is driven by structural alerts, ESOL solubility, SA score and the Lipinski /
  logP gates. A clean grade means "nothing this tool can see objects to", not
  "safe".
- **`ChemClass` is a heuristic.** The natural-product rule needs >= 12 heavy
  atoms before sp3/stereo richness counts, and the PROTAC rule excludes
  macrocycles; borderline molecules land in `Other` with the lowest weight.
- **Docking scores are imported, never computed.** MolForge has no receptor, no
  box and no scoring function. `Docking_Score` is whatever the external engine
  reported; the composite ranking re-weights it but adds no physics.

## Fingerprint reproducibility

- Fingerprints are identified by a **versioned, hashed spec**
  (`FingerprintSpec`: family, radius, bit count, count/sparse flags, chirality,
  feature flags, `library_version`). The spec hash is recorded in history, so a
  saved session names the exact fingerprint that produced a similarity score.
- Canonical default is **ECFP4-2048**: `morgan, radius=2, n_bits=2048,
  count=False, sparse=False, use_chirality=False, use_features=False`.
- Fingerprint **bits are never stored in the DataFrame** and never leave the
  machine (decision D7). They live in a sidecar store, keyed by `(dataset_uid,
  spec_hash)`.
- Similarity scores from the RDKit backend and the FPSim2 backend are asserted
  equal on the same spec (`tests/regression/test_fpsim2_equivalence.py`). The
  CUDA backend is validated the same way when a device is present.
- `tests/regression/test_golden.py` pins a SHA-256 of the on-bit set for every
  core spec on 20 reference molecules. A change there means the fingerprint
  definition changed and requires a deliberate baseline update.

## Salt policy and mixture flagging

- Standardization order is fixed: snapshot fragments -> `Cleanup` -> SaltRemover
  -> `LargestFragmentChooser(preferOrganic)` -> no-organic guard ->
  `Uncharger`. Every salt-table row is pinned in
  `tests/regression/test_salts.py`.
- A molecule whose fragments contain **no carbon** is never rewritten: it is
  flagged `inorganic_only` and counted as a failed row, so a bare `[Ca+2]`
  record never appears as a "cleaned" structure.
- When salt stripping drops a **neutral organic** component, the row is flagged
  `mixture:N` (N = original fragment count) and the removed fragments are
  recorded in `_rdkitai_removed_fragments`. A loss is never silent.
- logD on a multi-component row is reported **and flagged** `mixture`: there is
  no single logD for a mixture.
- `_rdkitai_salt_flag` / `_rdkitai_removed_fragments` are engine-side audit
  columns. The exported `pipeline.py` reproduces the chemistry (structures and
  derived values) but not these two provenance columns; the session bundle
  (`results.csv`) keeps them.

## Known limitations

1. CDXML is read and written natively via RDKit; output formats also include
   SDF and CSV.
2. `.cdx` binary requires OpenBabel and the optional Convertia bridge;
   `.cdxml` is handled natively with no extra dependencies.
3. 2D layout, arrows, and colours are not preserved.
4. Strict mode limits AI usefulness: the model plans operations, it does not
   interpret chemistry. This is the intended trade-off for IP safety.
