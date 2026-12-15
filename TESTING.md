# MolForge — tester guide

Thank you for testing MolForge, a desktop cheminformatics workbench built on
RDKit. Everything runs locally on your CPU; no GPU and no internet connection
are needed. The optional AI assistant only ever sends column names and summary
statistics, never structures (see `PRIVACY.md`).

## Install

**Portable zip (recommended):** unzip `MolForge-<version>-win64-portable.zip`
into a local folder and double-click `Run MolForge.bat`, or run `MolForge.exe`
directly. Keep the `_internal` folder next to the executables. The workbench
opens in your browser at <http://localhost:8501>.

Windows may show a SmartScreen warning because the build is not code-signed.
Choose **More info → Run anyway**.

Requirements: 64-bit Windows 10 or 11, about 1.5 GB of disk space, and 8 GB of
RAM for libraries above roughly 100k molecules.

## What to try

1. **Load a library.** On **Setup & Run**, upload a CSV, SMI, TXT, SDF or CDXML
   file (up to 200 MB), type the path of a larger file on this computer, or
   paste SMILES, one per line. For a CSV, set the **SMILES column** name. Then
   click **Run calculations**.
2. **Choose what to calculate.** Open the sidebar **Options** panel. Each
   routine property is a toggle, grouped as Standardization, Physicochemical,
   Ionization (logD at a chosen pH) and Alerts & filters. Every other registered
   operation is in the **Advanced operations** list: pick one, fill in its
   parameters, and add it to the run queue.
3. **Read the results.** Structures, a property panel and Plotly distribution
   and scatter graphs appear beneath the upload panel. The **Show structures**
   selector switches between **One row**, **Selected rows** and **All rows**.
   The Table, Report and Audit tabs hold the result table, the per-step run
   report, and the rows that failed to parse.
4. **Browse.** **Explore** shows a structure browser and a paged grid of the
   loaded library.
5. **Export.** **Pipeline & Export**, and the results area, both offer
   **Download CSV** and **Download SDF** (2D coordinates plus the computed
   properties), with a CSV/JSON run report alongside.
6. **Large libraries.** Files above the configured limit (100,000,000 rows by
   default) are refused with a message. Turn on **Large libraries → allow
   inputs above the row limit** under Options to override it. Read a large file
   from its path rather than uploading it.
7. **AI assistant (optional).** Add an API key first; the app works fully
   without one.

The **MolForge command line** shortcut opens `molforge-cli.exe` for scripted use,
for example `molforge-cli properties in.csv out.csv`.

## Reporting a problem

Please include:

- **What you did:** the steps, the file type, and roughly how many molecules.
- **What happened** and what you expected.
- **A diagnostics bundle.** Run `molforge-cli diagnostics --out support.zip`.
  The zip holds versions, sanitised settings, the last log lines and operation
  timings. It never contains structures or SMILES.

If the app does not start at all, send `launcher_error.log` from the folder
holding `MolForge.exe`, if it exists, and anything in
`%USERPROFILE%\.rdkitai\logs`. You can also run the packaged self-check and
send its output:

```
molforge-cli pool-smoke
```

## Where things live

| What | Where |
| --- | --- |
| Program | the folder you unzipped, with `MolForge.exe` next to `_internal\` |
| Settings and logs | `%USERPROFILE%\.rdkitai` |
| API keys | Windows Credential Manager (never written to files) |

Delete `%USERPROFILE%\.rdkitai` to clear your settings and logs.

## Build verification

Recorded on 2026-12-15 on the committed build in `dist\` (`git_dirty: false`;
the shipped `build_info.json` names the exact commit it was built from), on
Windows 11, Python 3.12.10 and RDKit 2026.09.1.

| Check | Command | Result |
| --- | --- | --- |
| Release bundle contents | `python scripts\check_release_bundle.py dist\MolForge` | `bundle OK` |
| Frozen process pool | `MolForge.exe pool-smoke` | `pool-smoke OK` |
| Frozen workbench serves | start `MolForge.exe`, then GET `http://localhost:8501/_stcore/health` | `200 ok`; index page served |
| Frozen CLI | `molforge-cli.exe properties in.smi out.csv` | 3 rows written, with MW and CLogP |
| Launcher error log | after the runs above | absent |
| Headless workbench smoke | `python scripts\headless_smoke.py` (source tree) | `Headless workbench smoke: OK` |

The full default test suite passes (`pytest -m "not slow and not perf and not gpu"`).

`tests/stability/test_frozen_pool.py` is marked `slow`, so the default pytest
`addopts` deselect it. Run it with `-o addopts=""` to execute it.

The clean-VM run (unzip on a machine with no Python, then work through *What to
try*) stays with the person testing the build.
