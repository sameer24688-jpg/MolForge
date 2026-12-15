"""Headless command-line entry point for MolForge.

The engine is fully scriptable without Qt or any network access:

    python -m rdkitai.cli --help
    python -m rdkitai.cli convert input.smi output.sdf
    python -m rdkitai.cli properties input.smi output.csv
    python -m rdkitai.cli gui
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rdkitai.engine.io_chemdraw import read_cdxml
from rdkitai.engine.io_molecular import read_mol, read_sdf, read_smiles, write_sdf, write_smiles
from rdkitai.engine.io_tabular import read_csv, read_tsv, write_csv, write_tsv


def _read(path: str):
    """Read any supported input, keeping the parse failures for reporting."""
    suffix = Path(path).suffix.lower()
    try:
        return _read_by_suffix(path, suffix)
    except OSError as exc:
        # A missing/unreadable file is a user error, not a crash: report it in
        # one line instead of a traceback (scripts check the exit code).
        detail = exc.strerror or str(exc)
        raise SystemExit(f"error: cannot read {path}: {detail}") from None


def _read_by_suffix(path: str, suffix: str):
    if suffix == ".smi":
        return read_smiles(path)
    if suffix == ".txt":
        from rdkitai.engine.sniffer import sniff_txt

        kind = sniff_txt(path)
        if kind != "smiles_list":
            raise SystemExit(f"{path} is not a SMILES list (detected: {kind})")
        return read_smiles(path)
    if suffix == ".mol":
        return read_mol(path)
    if suffix == ".sdf":
        return read_sdf(path)
    if suffix == ".csv":
        return read_csv(path)
    if suffix == ".tsv":
        return read_tsv(path)
    if suffix == ".cdxml":
        return read_cdxml(path)
    raise SystemExit(f"Unsupported input format: {suffix or '(none)'}")


def _report_failures(result) -> None:
    """Warn on stderr when rows were dropped, so a short file is never silent."""
    if result.n_failed:
        first = result.failures[0].reason if result.failures else "unknown reason"
        print(
            f"warning: {result.n_failed} row(s) failed to parse (first: {first})",
            file=sys.stderr,
        )


def _fail_if_nothing_loaded(result, path: str) -> None:
    """Exit non-zero when the input could not produce a single row.

    Writing a 0-row output and exiting 0 makes a broken read look like a
    successful conversion, which is how a mistyped path or a non-UTF-8 export
    silently produced empty result files.
    """
    if len(result.dataset) or not result.failures:
        return
    raise SystemExit(
        f"error: no usable rows in {path}: {result.failures[0].reason}"
    )


def _write(dataset, path: str, gen3d: bool = False) -> None:
    suffix = Path(path).suffix.lower()
    if suffix == ".smi":
        write_smiles(dataset, path)
    elif suffix == ".sdf":
        write_sdf(dataset, path, gen3d=gen3d)
    elif suffix == ".mol":
        if len(dataset) != 1:
            raise SystemExit(
                f"error: .mol holds one molecule, the dataset has {len(dataset)} rows; "
                "write .sdf instead"
            )
        write_sdf(dataset, path, gen3d=gen3d)
    elif suffix == ".cdxml":
        from rdkitai.engine.io_chemdraw import write_cdxml

        write_cdxml(dataset, path)
    elif suffix == ".csv":
        write_csv(dataset, path)
    elif suffix == ".tsv":
        write_tsv(dataset, path)
    else:
        raise SystemExit(f"Unsupported output format: {suffix or '(none)'}")


def cmd_convert(args) -> int:
    result = _read(args.input)
    _report_failures(result)
    _fail_if_nothing_loaded(result, args.input)
    _write(result.dataset, args.output, gen3d=getattr(args, "gen3d", False))
    print(f"Converted {args.input} -> {args.output} ({len(result.dataset)} rows)")
    return 0


def cmd_properties(args) -> int:
    from rdkitai.engine import REGISTRY

    result = _read(args.input)
    _report_failures(result)
    _fail_if_nothing_loaded(result, args.input)
    dataset = result.dataset
    REGISTRY.execute("compute_properties", dataset, {})
    _write(dataset, args.output, gen3d=getattr(args, "gen3d", False))
    print(f"Computed properties for {len(dataset)} rows -> {args.output}")
    return 0


def cmd_gui(args) -> int:
    """Launch the Streamlit workbench in a browser."""
    from rdkitai.app import launch_app

    return launch_app(port=getattr(args, "port", 8501), headless=getattr(args, "headless", False))


def cmd_usage(args) -> int:  # noqa: ARG001 — report is the only mode
    from rdkitai.core import usage

    print(usage.format_report())
    return 0


def cmd_diagnostics(args) -> int:
    """Write a support bundle that contains no structures (P8.8)."""
    from rdkitai.diagnostics import write_bundle

    path = write_bundle(args.out)
    print(f"Diagnostics bundle: {path}")
    print("Contains versions, sanitised config, log tail and op timings; no structures.")
    return 0


def _pool_smoke_worker(x: int) -> int:
    """Module-level worker - required for Windows ``spawn`` process pools."""
    return x * x


def cmd_pool_smoke(args) -> int:  # noqa: ARG001 - the self-check takes no options
    """Self-check a ``spawn`` process pool, as frozen builds and testers need.

    Exits 0 and prints ``pool-smoke OK`` when a 2-worker spawn pool runs; a
    frozen build that cannot re-import its workers fails here instead of
    mid-run.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as executor:
            got = list(executor.map(_pool_smoke_worker, range(8)))
    except Exception as exc:  # noqa: BLE001 - a failed self-check reports, not raises
        print(f"pool-smoke failed: {exc}", file=sys.stderr)
        return 1
    if got != [i * i for i in range(8)]:
        print(f"pool-smoke mismatch: {got}", file=sys.stderr)
        return 1
    print("pool-smoke OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="molforge-cli", description="Privacy-conscious RDKit workflows"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    conv = sub.add_parser("convert", help="convert between supported file formats")
    conv.add_argument("input")
    conv.add_argument("output")
    conv.add_argument(
        "--gen3d",
        action="store_true",
        help="embed 3D conformers when writing SDF (otherwise 2D coordinates)",
    )
    conv.set_defaults(func=cmd_convert)

    props = sub.add_parser("properties", help="compute molecular properties")
    props.add_argument("input")
    props.add_argument("output")
    props.add_argument(
        "--gen3d",
        action="store_true",
        help="embed 3D conformers when writing SDF (otherwise 2D coordinates)",
    )
    props.set_defaults(func=cmd_properties)

    gui = sub.add_parser("gui", help="launch the Streamlit workbench")
    gui.add_argument("--port", type=int, default=8501, help="port for the local web server")
    gui.add_argument(
        "--headless",
        action="store_true",
        help="do not open a browser (use on a remote machine)",
    )
    gui.set_defaults(func=cmd_gui)

    usage = sub.add_parser("usage", help="show the local usage telemetry report")
    usage.add_argument(
        "--report", action="store_true", help="print op frequency and slowest ops"
    )
    usage.set_defaults(func=cmd_usage)

    diag = sub.add_parser(
        "diagnostics", help="write a support bundle (no structures, no SMILES)"
    )
    diag.add_argument(
        "--out", default=None, help="destination zip (default: ./rdkitai-diagnostics-*.zip)"
    )
    diag.set_defaults(func=cmd_diagnostics)

    smoke = sub.add_parser(
        "pool-smoke", help="self-check a spawn process pool (frozen build / tester)"
    )
    smoke.set_defaults(func=cmd_pool_smoke)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Load ~/.rdkitai/config.json so opt-in settings (e.g. usage_telemetry, P3.5)
    # take effect. Without this the singleton keeps its defaults forever.
    import contextlib

    from rdkitai.core.config import reload_config

    # A malformed config must not block the CLI; keep the safe defaults
    # (privacy_tier "strict", usage_telemetry off) in that case.
    with contextlib.suppress(OSError, ValueError, TypeError):
        reload_config()
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
