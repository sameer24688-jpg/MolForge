"""The package must stay free of the removed desktop toolkit.

Kept as a guard: the engine, CLI and Streamlit app must never import Qt or
pyqtgraph, so a stray import cannot creep back in after the GUI removal.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "rdkitai"
FORBIDDEN = ("PySide6", "pyqtgraph", "PyQt5", "PyQt6")


def test_package_does_not_import_qt():
    offenders: list[str] = []
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in FORBIDDEN:
            if f"import {token}" in text or f"from {token}" in text:
                offenders.append(f"{rel}: {token}")
    assert not offenders, "Qt reference found in the package:\n" + "\n".join(offenders)
