"""Session save/replay — ``project.json`` (P5.7).

A session records *how the dataset was produced*, not the dataset itself:

- ``input_path`` — the file to reload (structures are never embedded);
- ``preset_names`` — which presets were run, for the reader's benefit;
- ``resolved_ops`` — the explicit ``[{op, params}]`` list replayed on open;
- ``fingerprint_specs`` — the fingerprint presets that were used;
- ``rdkit_version`` — so a replay on a different RDKit is flagged, not silent;
- ``row_count`` — asserted after replay, so a silent change fails loudly.

Replay is deterministic because it runs the recorded ops, never a prompt (D4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdkitai.engine.dataset import Dataset
from rdkitai.project.config_io import read_json, write_json

#: File name used when the user does not choose one.
DEFAULT_SESSION_NAME = "project.json"


class SessionError(ValueError):
    """Raised when a session cannot be saved or replayed."""


@dataclass
class Session:
    """A recorded recipe for rebuilding a dataset."""

    input_path: str = ""
    preset_names: list[str] = field(default_factory=list)
    resolved_ops: list[dict[str, Any]] = field(default_factory=list)
    fingerprint_specs: list[str] = field(default_factory=list)
    rdkit_version: str = ""
    row_count: int | None = None
    app_version: str = "0.1.0"
    ui_state: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_path": self.input_path,
            "preset_names": list(self.preset_names),
            "resolved_ops": list(self.resolved_ops),
            "fingerprint_specs": list(self.fingerprint_specs),
            "rdkit_version": self.rdkit_version,
            "row_count": self.row_count,
            "app_version": self.app_version,
            "ui_state": dict(self.ui_state) if self.ui_state else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Session:
        if not isinstance(data, dict):
            raise SessionError("session file must contain a JSON object")
        ops = data.get("resolved_ops") or []
        if not isinstance(ops, list):
            raise SessionError("'resolved_ops' must be a list")
        ui_state = data.get("ui_state")
        return cls(
            input_path=str(data.get("input_path", "") or ""),
            preset_names=list(data.get("preset_names") or []),
            resolved_ops=[dict(step) for step in ops if isinstance(step, dict)],
            fingerprint_specs=list(data.get("fingerprint_specs") or []),
            rdkit_version=str(data.get("rdkit_version", "") or ""),
            row_count=data.get("row_count"),
            app_version=str(data.get("app_version", "0.1.0")),
            ui_state=dict(ui_state) if isinstance(ui_state, dict) else None,
        )


def _rdkit_version() -> str:
    from rdkit import rdBase

    return rdBase.rdkitVersion


def _fingerprint_specs(ops: list[dict[str, Any]]) -> list[str]:
    specs: list[str] = []
    for step in ops:
        params = step.get("params") or {}
        preset = params.get("preset")
        if preset and preset not in specs:
            specs.append(str(preset))
    return specs


def _preset_names_from_history(dataset: Dataset) -> list[str]:
    """Presets that ran, read from the history entries that carry them (B10)."""
    names: list[str] = []
    for entry in dataset.history:
        preset = entry.params.get("preset") if isinstance(entry.params, dict) else None
        if preset and preset not in names:
            names.append(str(preset))
    return names


def _is_file_path(source: str) -> bool:
    """True only for a source that names a real file (B11).

    A pasted-SMILES dataset records its provenance as text, not a path. Saving that
    text as ``input_path`` would make the session unreplayable.
    """
    return bool(source) and Path(source).suffix != "" and Path(source).exists()


def session_from_dataset(
    dataset: Dataset,
    input_path: str | None = None,
    preset_names: list[str] | None = None,
    ui_state: dict[str, Any] | None = None,
) -> Session:
    """Capture the dataset's history as a replayable session."""
    from rdkitai.engine.registry import REGISTRY

    resolved: list[dict[str, Any]] = []
    for entry in dataset.history:
        if entry.input_params:
            params = dict(entry.input_params)
        else:
            # Older history may lack input_params; keep only schema-valid keys so
            # output metadata (n_failed, n_removed, ...) is never replayed. A
            # recorded None is dropped as well: it means "default", and None is
            # not a valid value for a typed parameter (compute_logd records
            # pka_column=None, which used to make the whole session unreplayable).
            allowed = (
                set(REGISTRY.get(entry.name).schema.get("properties", {}))
                if entry.name in REGISTRY
                else set()
            )
            params = {
                k: v for k, v in entry.params.items() if k in allowed and v is not None
            }
        resolved.append({"op": entry.name, "params": params})
    # An explicit input_path is the caller's decision and is kept as given. A path
    # inferred from provenance must name a real file, so "pasted SMILES" is dropped (B11).
    if input_path:
        recorded_input = str(input_path)
    else:
        inferred = str(dataset.provenance.get("source", "") or "")
        recorded_input = inferred if _is_file_path(inferred) else ""
    return Session(
        input_path=recorded_input,
        preset_names=list(preset_names or _preset_names_from_history(dataset)),
        resolved_ops=resolved,
        fingerprint_specs=_fingerprint_specs(resolved),
        rdkit_version=_rdkit_version(),
        row_count=len(dataset),
        ui_state=dict(ui_state) if ui_state else None,
    )


def save_session(session: Session, path: str | Path) -> Path:
    """Write *session* to *path* as JSON."""
    target = Path(path)
    write_json(target, session.to_dict())
    return target


def load_session(path: str | Path) -> Session:
    """Read and validate a session file."""
    return Session.from_dict(read_json(path))


def _read_input(path: str) -> Dataset:
    """Read a session input file with engine I/O only (no GUI dependency)."""
    from pathlib import Path

    from rdkitai.engine.io_chemdraw import read_cdxml
    from rdkitai.engine.io_molecular import read_mol, read_sdf, read_smiles
    from rdkitai.engine.io_tabular import read_csv, read_tsv

    suffix = Path(path).suffix.lower()
    readers = {
        ".smi": read_smiles,
        ".mol": read_mol,
        ".sdf": read_sdf,
        ".csv": read_csv,
        ".tsv": read_tsv,
        ".cdxml": read_cdxml,
    }
    if suffix == ".txt":
        from rdkitai.engine.sniffer import sniff_txt

        if sniff_txt(path) != "smiles_list":
            raise SessionError(f"{path} is not a SMILES list")
        return read_smiles(path).dataset
    reader = readers.get(suffix)
    if reader is None:
        raise SessionError(f"Unsupported session input format: {suffix or '(none)'}")
    return reader(path).dataset


def replay_session(
    session: Session,
    dataset: Dataset | None = None,
) -> Dataset:
    """Replay a session's resolved ops on *dataset* (or its recorded input file).

    Raises:
        SessionError: when there is nothing to replay, an op is unknown, or the
            final row count does not match the recorded value.
    """
    if dataset is None:
        if not session.input_path:
            raise SessionError("session has no input_path and no dataset was supplied")
        dataset = _read_input(session.input_path)

    from rdkitai.engine.registry import REGISTRY

    for index, step in enumerate(session.resolved_ops):
        name = step.get("op")
        params = step.get("params") or {}
        if not isinstance(name, str) or name not in REGISTRY:
            raise SessionError(f"session step {index} references unknown op {name!r}")
        REGISTRY.execute(name, dataset, params)

    if session.row_count is not None and len(dataset) != session.row_count:
        raise SessionError(
            f"replay produced {len(dataset)} rows, session recorded {session.row_count}"
        )
    return dataset
