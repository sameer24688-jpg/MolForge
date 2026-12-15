"""``python -m rdkitai`` entry point, also the frozen ``MolForge.exe`` launcher.

Delegates to :func:`rdkitai.cli.main` after calling
``multiprocessing.freeze_support()`` so process pools are safe in frozen
builds and under ``spawn`` on Windows.

With no arguments (double-clicking the frozen ``MolForge.exe`` or running
``Run MolForge.bat``) it opens the Streamlit workbench. Any argument is passed
straight to the CLI, so ``MolForge.exe pool-smoke`` and ``molforge-cli.exe
properties in.csv out.csv`` both work. A fatal startup error is recorded in
``launcher_error.log`` next to the executable for a no-console build.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import sys
import traceback
from pathlib import Path


def _launcher_error_path() -> Path:
    """``launcher_error.log`` next to the frozen exe (absent after a good run)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "launcher_error.log"
    return Path(__file__).resolve().parent / "launcher_error.log"


def _report_launcher_error(exc: BaseException) -> None:
    """Record a fatal startup error where the launcher and tester can read it."""
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    message = f"MolForge failed to start:\n\n{text}"
    # stderr is None in a no-console build, so even the report must not raise.
    with contextlib.suppress(Exception):
        print(message, file=sys.stderr)
    if getattr(sys, "frozen", False):
        with contextlib.suppress(OSError):
            _launcher_error_path().write_text(message, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    if argv is None:
        argv = sys.argv[1:]
    # No subcommand (double-click / the portable launcher) -> open the workbench.
    if not argv:
        argv = ["gui"]
    from rdkitai.cli import main as cli_main

    return int(cli_main(argv))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - last-chance launcher guard
        _report_launcher_error(exc)
        raise SystemExit(1) from exc

