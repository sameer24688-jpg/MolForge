"""P5.7 — session save/replay: project.json records the recipe, not the data."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.registry import REGISTRY
from rdkitai.project.session import (
    Session,
    SessionError,
    load_session,
    replay_session,
    save_session,
    session_from_dataset,
)


def _build_dataset() -> Dataset:
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CC(=O)O", "CCO"]}))
    REGISTRY.execute("sanitize", ds, {})
    REGISTRY.execute("compute_mw", ds, {})
    REGISTRY.execute("dedupe", ds, {"key": "canonical_smiles"})
    return ds


def test_session_records_the_recipe(tmp_path):
    ds = _build_dataset()
    session = session_from_dataset(ds, input_path="lib.smi", preset_names=["clean-v1"])
    assert session.row_count == len(ds)
    assert session.input_path == "lib.smi"
    assert session.preset_names == ["clean-v1"]
    assert [step["op"] for step in session.resolved_ops] == [
        "sanitize",
        "compute_mw",
        "dedupe",
    ]
    assert session.rdkit_version

    path = save_session(session, tmp_path / "project.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "input_path",
        "preset_names",
        "resolved_ops",
        "fingerprint_specs",
        "rdkit_version",
        "row_count",
    ):
        assert key in data, key


def test_session_roundtrip_replays_to_the_same_row_count(tmp_path):
    """Exit: opening a session replays the ops and the row count matches."""
    ds = _build_dataset()
    path = save_session(session_from_dataset(ds, input_path="lib.smi"), tmp_path / "p.json")
    session = load_session(path)

    fresh = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CC(=O)O", "CCO"]}))
    replayed = replay_session(session, fresh)
    assert len(replayed) == session.row_count
    assert "MW" in replayed.df.columns


def test_replay_from_the_input_path(tmp_path):
    source = tmp_path / "lib.smi"
    source.write_text("CCO\nc1ccccc1\nCC(=O)O\nCCO\n", encoding="utf-8")
    ds = _build_dataset()
    session = session_from_dataset(ds, input_path=str(source))
    replayed = replay_session(session)
    assert len(replayed) == session.row_count


def test_row_count_mismatch_fails_loudly():
    session = Session(resolved_ops=[{"op": "sanitize", "params": {}}], row_count=99)
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO"]}))
    with pytest.raises(SessionError, match="row_count|recorded 99|recorded"):
        replay_session(session, ds)


def test_unknown_op_fails_loudly():
    session = Session(resolved_ops=[{"op": "not_an_op", "params": {}}])
    with pytest.raises(SessionError, match="unknown op"):
        replay_session(session, Dataset(pd.DataFrame({"SMILES": ["CCO"]})))


def test_session_without_input_or_dataset_fails():
    with pytest.raises(SessionError, match="input_path"):
        replay_session(Session())


def test_fingerprint_specs_are_captured():
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))
    REGISTRY.execute("compute_fingerprint", ds, {"preset": "ECFP4-2048"})
    session = session_from_dataset(ds)
    assert session.fingerprint_specs == ["ECFP4-2048"]


def test_bad_session_file_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"resolved_ops": "not a list"}', encoding="utf-8")
    with pytest.raises(SessionError):
        load_session(path)


def test_session_with_an_op_called_on_defaults_replays(tmp_path):
    """compute_logd records pka_column=None; replay rejected it as a bad string.

    The recorded default (None) must be dropped rather than replayed, so a
    session captured after a descriptor pass opens again.
    """
    ds = Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]}))
    REGISTRY.execute("compute_logd", ds, {})
    session = session_from_dataset(ds)
    assert None not in session.resolved_ops[0]["params"].values()

    save_session(session, tmp_path / "project.json")
    replayed = replay_session(
        load_session(tmp_path / "project.json"),
        dataset=Dataset(pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"]})),
    )
    assert len(replayed) == 2
    assert "LogD_pH7.4" in replayed.columns
