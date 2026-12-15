"""P3.5 — opt-in local usage telemetry: op names and timings, never structures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from rdkitai.core import usage
from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset


def _enable(monkeypatch, tmp_path: Path) -> Path:
    target = tmp_path / "usage.jsonl"
    monkeypatch.setattr(usage, "is_enabled", lambda: True)
    monkeypatch.setattr(usage, "usage_path", lambda: target)
    return target


def test_disabled_by_default(tmp_path):
    target = tmp_path / "usage.jsonl"
    assert usage.record_op("compute_mw", dataset_rows=1, duration_ms=1.0, path=target) is False
    assert not target.exists()


def test_event_carries_only_allowed_keys(tmp_path, monkeypatch):
    target = _enable(monkeypatch, tmp_path)
    assert usage.record_op(
        "compute_mw", dataset_rows=7, params_changed=["n_bits"], duration_ms=1.25
    )
    events = usage.read_events(target)
    assert len(events) == 1
    assert set(events[0]) <= set(usage.ALLOWED_KEYS)
    assert events[0]["op"] == "compute_mw"
    assert events[0]["dataset_rows"] == 7
    assert events[0]["params_changed"] == ["n_bits"]
    assert events[0]["cancelled"] is False


def test_no_structure_is_ever_written(tmp_path, monkeypatch):
    target = _enable(monkeypatch, tmp_path)
    usage.record_op(
        "similarity_search",
        dataset_rows=2,
        params_changed=["query"],  # the name only — never the SMILES value
        duration_ms=3.0,
    )
    text = target.read_text(encoding="utf-8")
    assert "CCO" not in text
    assert "SMILES" not in text
    assert "c1ccccc1" not in text


def test_registry_execute_records_when_enabled(tmp_path, monkeypatch):
    target = _enable(monkeypatch, tmp_path)
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))
    REGISTRY.execute("compute_mw", ds, {})
    events = usage.read_events(target)
    assert events[-1]["op"] == "compute_mw"
    assert events[-1]["dataset_rows"] == 2
    assert events[-1]["params_changed"] == []
    assert events[-1]["duration_ms"] >= 0.0


def test_default_change_rate_is_reported(tmp_path, monkeypatch):
    target = _enable(monkeypatch, tmp_path)
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))
    REGISTRY.execute("dedupe", ds, {})
    REGISTRY.execute("dedupe", ds, {"key": "inchikey"})
    data = usage.report(usage.read_events(target))
    row = next(entry for entry in data["ops"] if entry["op"] == "dedupe")
    assert row["count"] == 2
    assert row["default_change_rate"] == 0.5
    assert data["slowest"][0]["op"] == "dedupe"


def test_report_on_an_empty_log_says_how_to_enable(tmp_path):
    text = usage.format_report([])
    assert "No usage events" in text
    assert "opt-in" in text


def test_cli_usage_report(tmp_path, monkeypatch, capsys):
    from rdkitai.cli import main

    target = _enable(monkeypatch, tmp_path)
    usage.record_op("compute_mw", dataset_rows=5, duration_ms=2.0)
    assert main(["usage", "--report"]) == 0
    out = capsys.readouterr().out
    assert "compute_mw" in out
    assert target.exists()


def test_module_has_no_network_dependency():
    source = Path(usage.__file__).read_text(encoding="utf-8").lower()
    for token in ("http", "requests", "openai", "socket", "urllib"):
        assert token not in source, f"usage telemetry must stay local (found {token!r})"


def test_malformed_lines_are_skipped(tmp_path):
    target = tmp_path / "usage.jsonl"
    target.write_text('{"op": "compute_mw", "slug": "x"}\nnot json\n', encoding="utf-8")
    events = usage.read_events(target)
    assert events == [{"op": "compute_mw"}]


@pytest.mark.parametrize("event_count", [0, 3])
def test_report_shape(event_count):
    events = [
        {"op": "a", "dataset_rows": 1, "params_changed": [], "duration_ms": 1.0, "cancelled": False}
        for _ in range(event_count)
    ]
    data = usage.report(events)
    assert data["total_ops"] == event_count
    assert isinstance(data["ops"], list)
    assert isinstance(data["slowest"], list)
