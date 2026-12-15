"""Tests for scripts/check_release_bundle.py (the P8.7 release gate)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_release_bundle.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_release_bundle", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


checker = _load()


def _make_bundle(root: Path, *, docs_in_internal: bool, with_build_info: bool = True) -> Path:
    """Create the layout PyInstaller 6 actually produces."""
    bundle = root / "MolForge"
    (bundle / "_internal").mkdir(parents=True)
    (bundle / "MolForge.exe").write_bytes(b"MZ")
    (bundle / "molforge-cli.exe").write_bytes(b"MZ")
    (bundle / "Run MolForge.bat").write_text("@echo off\n", encoding="ascii")
    docs_dir = bundle / "_internal" if docs_in_internal else bundle
    for doc in checker.REQUIRED_DOCS:
        (docs_dir / doc).write_text("# doc\n", encoding="utf-8")
    if with_build_info:
        (docs_dir / "build_info.json").write_text(
            json.dumps(dict.fromkeys(checker.BUILD_INFO_KEYS, "x")), encoding="utf-8"
        )
    return bundle


def test_complete_bundle_passes(tmp_path):
    bundle = _make_bundle(tmp_path, docs_in_internal=False)
    assert checker.check(bundle) == []


def test_docs_under_internal_are_accepted(tmp_path):
    """PyInstaller 6 ships `datas` under _internal/; that is still shippable."""
    bundle = _make_bundle(tmp_path, docs_in_internal=True)
    assert checker.check(bundle) == []


def test_missing_build_info_is_reported(tmp_path):
    bundle = _make_bundle(tmp_path, docs_in_internal=True, with_build_info=False)
    problems = checker.check(bundle)
    assert any("build_info.json" in problem for problem in problems)


def test_missing_launcher_is_reported(tmp_path):
    bundle = _make_bundle(tmp_path, docs_in_internal=False)
    (bundle / "Run MolForge.bat").unlink()
    assert any("launcher" in problem for problem in checker.check(bundle))


def test_cupy_package_is_reported(tmp_path):
    bundle = _make_bundle(tmp_path, docs_in_internal=False)
    assert checker.check(bundle) == []
    (bundle / "_internal" / "cupy").mkdir()
    assert any("cupy" in problem for problem in checker.check(bundle))


def test_missing_cli_exe_is_reported(tmp_path):
    bundle = _make_bundle(tmp_path, docs_in_internal=False)
    (bundle / "molforge-cli.exe").unlink()
    assert any("molforge-cli.exe" in problem for problem in checker.check(bundle))


def test_launcher_error_log_is_reported(tmp_path):
    bundle = _make_bundle(tmp_path, docs_in_internal=False)
    (bundle / "launcher_error.log").write_text("Traceback...", encoding="utf-8")
    assert any("launcher_error.log" in problem for problem in checker.check(bundle))


def test_main_exit_codes(tmp_path, capsys):
    good = _make_bundle(tmp_path / "good", docs_in_internal=False)
    assert checker.main([str(good)]) == 0

    bad = _make_bundle(tmp_path / "bad", docs_in_internal=False)
    (bad / "MolForge.exe").unlink()
    assert checker.main([str(bad)]) == 1
    assert "NOT shippable" in capsys.readouterr().err


def test_directory_that_is_not_a_bundle(tmp_path):
    assert checker.check(tmp_path / "nope") == [
        f"{tmp_path / 'nope'} is not a directory"
    ]
