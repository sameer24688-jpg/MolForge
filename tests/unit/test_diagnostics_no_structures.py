"""P8.8 - the diagnostics bundle never carries structural data.

The bundle is a support artefact: versions, sanitised config, log tail and op
timings. A structure (SMILES, InChI, InChIKey, fingerprint) reaching it would
be a privacy defect, so the dataset is deliberately populated with marker
structures and every file in the zip is scanned for them.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

from rdkitai.diagnostics import LOG_TAIL_LINES, collect, write_bundle
from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset

# Distinctive strings that must never appear in a bundle.
MARKER_SMILES = "Clc1ccc(cc1)C(Cl)(Cl)Cl"
MARKER_INCHIKEY = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
MARKERS = (MARKER_SMILES, MARKER_INCHIKEY, "InChI=1S", "on_bits")

FAKE_KEY = "sk-" + "a" * 40


def _fake_log_dir(tmp_path: Path, home: Path) -> Path:
    log_dir = home / ".rdkitai" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"2026-11-21 10:00:{i:02d} INFO op compute_mw rows={i}"
        for i in range(LOG_TAIL_LINES + 20)
    ]
    lines.append(f"2026-11-21 10:30:00 ERROR provider rejected key {FAKE_KEY}")
    lines.append(f"2026-11-21 10:31:00 INFO opened {home / 'library.smi'}")
    (log_dir / "rdkitai.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return log_dir


def _dataset_with_markers() -> Dataset:
    ds = Dataset(pd.DataFrame({"SMILES": [MARKER_SMILES, "CCO"]}), smiles_col="SMILES")
    REGISTRY.execute("sanitize", ds, {})
    REGISTRY.execute("compute_mw", ds, {})
    REGISTRY.execute("compute_inchikey", ds, {})
    ds.set_provenance(source=f"/home/chemist/{MARKER_INCHIKEY}.smi")
    return ds


def test_bundle_contains_no_structures(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    log_dir = _fake_log_dir(tmp_path, home)
    _dataset_with_markers()

    bundle = write_bundle(tmp_path / "diag.zip", log_dir=log_dir)

    with zipfile.ZipFile(bundle) as archive:
        assert sorted(archive.namelist()) == ["README.txt", "diagnostics.json", "logs.txt"]
        for name in archive.namelist():
            text = archive.read(name).decode("utf-8")
            for marker in MARKERS:
                assert marker not in text, f"{marker!r} leaked into {name}"


def test_bundle_redacts_home_and_api_keys(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    log_dir = _fake_log_dir(tmp_path, home)

    bundle = write_bundle(tmp_path / "diag.zip", log_dir=log_dir)

    with zipfile.ZipFile(bundle) as archive:
        logs = archive.read("logs.txt").decode("utf-8")
        payload = json.loads(archive.read("diagnostics.json"))
    assert FAKE_KEY not in logs
    assert "***" in logs
    assert str(home) not in logs
    assert str(home) not in json.dumps(payload)


def test_log_tail_is_bounded_and_ordered(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    log_dir = _fake_log_dir(tmp_path, home)

    bundle = write_bundle(tmp_path / "diag.zip", log_dir=log_dir)
    with zipfile.ZipFile(bundle) as archive:
        logs = archive.read("logs.txt").decode("utf-8").splitlines()
    assert len([line for line in logs if line.strip()]) <= LOG_TAIL_LINES + 2
    assert "op compute_mw rows=0" not in logs
    assert any("rows=" in line for line in logs)


def test_collect_reports_versions_and_capabilities(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    payload = collect(log_dir=_fake_log_dir(tmp_path, home), usage_path=tmp_path / "none.jsonl")
    assert payload["schema_version"] == 1
    assert payload["versions"]["rdkitai"]
    assert payload["versions"]["rdkit"]["version"]
    assert "cuda_available" in payload["capabilities"]
    assert payload["config"]["privacy_tier"] in {"strict", "standard", "open"}
    assert payload["op_timings"]["events"] == 0


def test_config_summary_redacts_paths(tmp_path: Path, monkeypatch):
    from rdkitai.core.config import get_config
    from rdkitai.diagnostics import config_summary

    home = str(Path.home())
    monkeypatch.setattr(get_config(), "default_provider", f"{home}/provider.json", raising=False)
    summary = config_summary()
    assert home not in json.dumps(summary)
    assert "~" in summary["default_provider"]


def test_cli_diagnostics_writes_the_bundle(tmp_path: Path, capsys):
    from rdkitai.cli import main

    target = tmp_path / "support.zip"
    assert main(["diagnostics", "--out", str(target)]) == 0
    assert target.exists()
    with zipfile.ZipFile(target) as archive:
        assert "diagnostics.json" in archive.namelist()
    assert "no structures" in capsys.readouterr().out
