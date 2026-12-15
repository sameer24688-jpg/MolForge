# Privacy

MolForge is designed for **IP-protected medicinal chemistry work**. The core
constraint is that no structure or sensitive data may reach a provider that
could train on it.

## Privacy tiers

| Tier | Structures sent to LLM | Use case |
|---|---|---|
| **Strict** (default) | **Never.** Only column names, row counts, aggregate stats. | IP-protected project work |
| **Redacted** | Never raw. Murcko scaffolds only, per-request explicit approval. | Shared chemotypes |
| **Local-only** | Nothing leaves the machine (Ollama / llama.cpp). | Maximum protection |

## What may leave the machine (Strict)

File names, detected formats, row and column counts, column *names*, aggregate
statistics (mean/min/max MW, LogP range), operation names, and error messages
with structures stripped.

## What must never leave (Strict)

SMILES, SMARTS derived from user data, InChI, InChIKey, molblocks, SDF text,
CDXML text, SVG or PNG renders, base64 images, notebook contents, or any raw
file content.

## Depictions and fingerprints are structural

Two artefacts look harmless and are not:

- **Depictions** (SVG, PNG, base64 image data) are a *view* of a structure
  (decision D3). They encode the molecule exactly and are treated as structure:
  never in an LLM payload, never in history, never in a diagnostic bundle.
- **Fingerprints** (bit vectors, on-bit indices, similarity matrices) are
  derived from structure and are reversible enough to be treated the same way.
  They live in a local sidecar store keyed by `(dataset_uid, spec_hash)` and are
  never serialised into a DataFrame cell or an outbound payload.

`rdkitai diagnostics` follows the same rule: the bundle contains versions,
sanitised configuration, the last 500 log lines and op timings, and asserts in
`tests/unit/test_diagnostics_no_structures.py` that no SMILES, InChI, InChIKey
or fingerprint data can reach it.

## Enforcement — code, not policy

1. **Egress filter** (`privacy/egress_filter.py`) — every outbound payload
   passes a serializer that drops structural keys, then a regex tripwire scans
   the final JSON string; on a hit it **raises and blocks the send**.
2. **Schema-only prompts** — the model receives a schema
   (`columns: [ID, MW, CLogP]`, `n_rows: 568`), never cell values.
3. **OpenRouter hardening** — every call requests zero-data-retention (ZDR)
   routing, and the app refuses to operate in Strict mode if the account
   permits training-capable routing.
4. **Audit log** (`privacy/audit_log.py`) — append-only JSONL recording
   provider, model, tier, byte count, and payload SHA-256. Never logs keys.
5. **Fail closed** — if the egress filter itself raises, the request is
   **not** sent.

API keys are stored in the system keyring (never in config files, logs, or
the audit trail) and are write-only in the UI.
