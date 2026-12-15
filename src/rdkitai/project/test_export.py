"""Export a session as a pytest test that asserts its own result counts.

The generated test replays the session through the engine's own readers and
op registry (the source of truth), then asserts the final row count and the
number of operations match the recorded session.
"""

from __future__ import annotations

from pathlib import Path

from rdkitai.engine.dataset import Dataset


def build_test_module(dataset: Dataset, output_path: str | Path | None = None) -> str:
    """Return the text of a ``test_pipeline.py`` reproducing the session."""
    output_path = Path(output_path or "output.csv")
    source = str(dataset.provenance.get("source", "input.smi"))
    n_final = len(dataset)
    n_ops = len(dataset.history)

    step_lines = []
    for i, op in enumerate(dataset.history, start=1):
        step_lines.append(f"    REGISTRY.execute({op.name!r}, ds, {op.input_params!r})")
        step_lines.append(f"    assert len(ds.history) == {i}")
        device = op.params.get("device")
        if device:
            # P7.4 — the replay must use the same device/backend class.
            step_lines.append(
                f"    assert ds.history[{i - 1}].params.get('device') == {device!r}"
            )
    steps = "\n".join(step_lines)

    return f'''"""Generated regression test — reproduces an MolForge session.

Replays the recorded operation history through the engine and asserts the
final row count matches the session that produced it.
"""

from __future__ import annotations

from pathlib import Path

from rdkitai.engine import REGISTRY
from rdkitai.engine.io_chemdraw import read_cdxml
from rdkitai.engine.io_molecular import read_mol, read_sdf, read_smiles
from rdkitai.engine.io_tabular import read_csv, read_tsv

INPUT = {source!r}
OUTPUT = {str(output_path)!r}


def _read(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".smi":
        return read_smiles(path).dataset
    if suffix == ".txt":
        return read_smiles(path).dataset
    if suffix == ".mol":
        return read_mol(path).dataset
    if suffix == ".sdf":
        return read_sdf(path).dataset
    if suffix == ".csv":
        return read_csv(path).dataset
    if suffix == ".tsv":
        return read_tsv(path).dataset
    if suffix == ".cdxml":
        return read_cdxml(path).dataset
    raise ValueError(f"unsupported input format: {{suffix}}")


def test_pipeline_reproduces_result():
    ds = _read(INPUT)
{steps}
    assert len(ds) == {n_final}, f"expected {{ {n_final} }} rows, got {{len(ds)}}"
    assert len(ds.history) == {n_ops}
    ds.df.to_csv(OUTPUT, index=False)
    assert Path(OUTPUT).exists()
'''


def export_test(
    dataset: Dataset,
    path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Write a ``test_pipeline.py`` that passes under pytest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_test_module(dataset, output_path), encoding="utf-8")
    return path
