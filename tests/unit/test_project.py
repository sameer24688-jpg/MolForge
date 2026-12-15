"""Tests for project formats: config_io, scaffold, skill_writer, exports."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
import pandas as pd
import pytest

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_chemdraw import read_cdxml
from rdkitai.engine.io_molecular import read_smiles
from rdkitai.engine.io_tabular import write_csv
from rdkitai.project.config_io import (
    ConfigFormatError,
    read_config,
    read_json,
    read_toml,
    read_yaml,
    write_config,
    write_json,
    write_toml,
    write_yaml,
)
from rdkitai.project.notebook_export import export_notebook
from rdkitai.project.scaffold import scaffold_project
from rdkitai.project.script_export import export_pipeline
from rdkitai.project.skill_writer import (
    SkillFrontmatterError,
    parse_frontmatter,
    write_skill,
)
from rdkitai.project.test_export import export_test

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "n": {"type": "integer"}},
    "required": ["name"],
}


class TestConfigIO:
    def test_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.json"
            write_json(p, {"name": "x", "n": 1})
            assert read_json(p) == {"name": "x", "n": 1}

    def test_yaml_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.yaml"
            write_yaml(p, {"name": "x", "list": [1, 2, 3]})
            assert read_yaml(p)["name"] == "x"
            assert read_yaml(p)["list"] == [1, 2, 3]

    def test_toml_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.toml"
            write_toml(p, {"name": "x", "n": 5})
            assert read_toml(p)["n"] == 5

    def test_dispatch_by_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ext, val in [(".json", 1), (".yaml", 2), (".toml", 3)]:
                p = Path(tmp) / f"c{ext}"
                write_config(p, {"name": "x", "n": val})
                assert read_config(p)["n"] == val

    def test_malformed_json_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            p.write_text("{not json", encoding="utf-8")
            with pytest.raises(ConfigFormatError, match="invalid JSON"):
                read_json(p)

    def test_malformed_toml_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.toml"
            p.write_text("x = [unclosed", encoding="utf-8")
            with pytest.raises(ConfigFormatError, match="invalid TOML"):
                read_toml(p)

    def test_schema_validation_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.json"
            write_json(p, {"n": 1})
            with pytest.raises(ConfigFormatError, match="validation"):
                read_json(p, SCHEMA)


class TestScaffold:
    def test_generated_files_parse(self):
        import tomllib

        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            written = scaffold_project(
                Path(tmp) / "proj", "Demo Project", description="A demo", author="Alice"
            )
            # pyproject.toml parses with tomllib
            with open(written["pyproject"], "rb") as fh:
                assert tomllib.load(fh)["project"]["name"] == "demo-project"
            # environment.yml parses with PyYAML
            env = yaml.safe_load(written["environment"].read_text(encoding="utf-8"))
            assert env["name"] == "demo-project"
            # README and policy exist
            assert written["readme"].exists()
            assert written["chemistry_policy"].exists()
            assert "rdkit" in written["requirements"].read_text(encoding="utf-8")


class TestSkillWriter:
    def test_frontmatter_valid_and_name_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "my-skill"
            path = write_skill(folder, "my-skill", "A demo skill.", body="## Usage\n")
            text = path.read_text(encoding="utf-8")
            fm = parse_frontmatter(text)
            assert fm["name"] == "my-skill"
            assert 0 < len(fm["description"]) < 1024

    def test_name_mismatch_raises(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            pytest.raises(SkillFrontmatterError, match="must match"),
        ):
            write_skill(Path(tmp) / "a", "b", "desc")

    def test_empty_description_raises(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            pytest.raises(SkillFrontmatterError, match="non-empty"),
        ):
            write_skill(Path(tmp) / "x", "x", "")


class TestScriptExport:
    def _pipeline_dataset(self, tmp: str) -> tuple[Dataset, Path, Path]:
        src = Path(tmp) / "in.smi"
        src.write_text("CCO\nc1ccccc1\nCC(=O)O\nCCCCCCCCCC\n", encoding="utf-8")
        ds = read_smiles(src).dataset
        REGISTRY.execute("sanitize", ds, {})
        REGISTRY.execute("compute_mw", ds, {})
        REGISTRY.execute("filter_numeric_range", ds, {"column": "MW", "min": 0, "max": 100})
        out = Path(tmp) / "engine.csv"
        write_csv(ds, out)
        return ds, src, out

    def test_exported_script_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds, src, engine_out = self._pipeline_dataset(tmp)
            script = export_pipeline(ds, Path(tmp) / "out.csv", input_path=src)
            result = subprocess.run(
                [sys.executable, str(script), str(src), str(Path(tmp) / "script.csv")],
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr
            assert (Path(tmp) / "script.csv").read_bytes() == engine_out.read_bytes()

    def test_exported_script_with_molecule_transform(self):
        """A molecule transform (sanitize) must appear in the exported script."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.smi"
            src.write_text("CCO\nc1ccccc1\n", encoding="utf-8")
            ds = read_smiles(src).dataset
            REGISTRY.execute("sanitize", ds, {})
            script = export_pipeline(ds, Path(tmp) / "out.csv", input_path=src)
            text = script.read_text(encoding="utf-8")
            assert "for m in mols" in text  # regression: the transform loop
            result = subprocess.run(
                [sys.executable, str(script), str(src), str(Path(tmp) / "script.csv")],
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr

    def test_unsupported_op_raises(self):
        """An op that cannot be replayed from one SMILES list fails closed."""
        from rdkitai.engine.dataset import Operation
        from rdkitai.project.script_export import ExportError

        ds = Dataset(pd.DataFrame({"SMILES": ["CCO"]}))
        ds._history.append(Operation("not_a_real_op", {}, 1, 1))
        with tempfile.TemporaryDirectory() as tmp, pytest.raises(ExportError):
            export_pipeline(ds, Path(tmp) / "o.csv", input_path=Path(tmp) / "i.smi")


class TestNotebookExport:
    def test_notebook_validates_and_has_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.smi"
            src.write_text("CCO\nc1ccccc1\n", encoding="utf-8")
            ds = read_smiles(src).dataset
            REGISTRY.execute("compute_mw", ds, {})
            path = export_notebook(ds, Path(tmp) / "p.ipynb", input_path=src)
            nb = nbformat.read(str(path), as_version=4)
            nbformat.validate(nb)
            assert len(nb.cells) >= 3
            # Notebook bootstrap must use the import path that actually works.
            bootstrap = next(c.source for c in nb.cells if c.cell_type == "code")
            assert "from rdkit.Chem.MolStandardize import rdMolStandardize" in bootstrap


class TestAcceptanceWorkflow:
    """BUILD_PLAN §8.5: CDXML → standardize → filter → export artifacts."""

    def test_cdxml_plate_to_exports(self):
        from rdkitai.engine.io_molecular import write_sdf, write_smiles
        from rdkitai.engine.io_render import write_svg
        from rdkitai.project.script_export import export_pipeline

        plate = FIXTURES / "plate_4_compounds.cdxml"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = read_cdxml(plate).dataset
            assert len(ds) == 4
            REGISTRY.execute("sanitize", ds, {})
            REGISTRY.execute("strip_salts", ds, {})
            REGISTRY.execute("compute_properties", ds, {})
            REGISTRY.execute("filter_lipinski", ds, {})
            assert len(ds) == 4

            write_sdf(ds, tmp_path / "out.sdf")
            write_csv(ds, tmp_path / "out.csv")
            write_svg(ds, tmp_path / "grid.svg")
            write_smiles(ds, tmp_path / "out.smi")
            script = export_pipeline(ds, tmp_path / "out.csv", input_path=tmp_path / "out.smi")
            nb_path = export_notebook(
                ds, tmp_path / "session.ipynb", input_path=tmp_path / "out.smi"
            )
            test_path = export_test(
                ds, tmp_path / "test_pipeline.py", output_path=tmp_path / "regen.csv"
            )

            assert (tmp_path / "out.sdf").exists()
            assert (tmp_path / "out.csv").read_text(encoding="utf-8").startswith("SMILES")
            assert "<svg" in (tmp_path / "grid.svg").read_text(encoding="utf-8")
            assert script.exists()
            nb = nbformat.read(str(nb_path), as_version=4)
            nbformat.validate(nb)

            result = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    str(tmp_path / "out.smi"),
                    str(tmp_path / "script.csv"),
                ],
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr
            assert (tmp_path / "script.csv").exists()

            # Generated regression test must replay via registry op names.
            result = subprocess.run(
                [sys.executable, "-m", "pytest", str(test_path), "-q"],
                capture_output=True,
                text=True,
                cwd=tmp,
            )
            assert result.returncode == 0, result.stdout + result.stderr


class TestTestExport:
    def test_generated_test_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.smi"
            src.write_text("CCO\nc1ccccc1\nCC(=O)O\n", encoding="utf-8")
            ds = read_smiles(src).dataset
            REGISTRY.execute("sanitize", ds, {})
            REGISTRY.execute("compute_mw", ds, {})
            REGISTRY.execute("filter_numeric_range", ds, {"column": "MW", "min": 0, "max": 100})
            test_path = export_test(
                ds, Path(tmp) / "test_pipeline.py", output_path=Path(tmp) / "out.csv"
            )
            result = subprocess.run(
                [sys.executable, "-m", "pytest", str(test_path), "-q"],
                capture_output=True,
                text=True,
                cwd=tmp,
            )
            assert result.returncode == 0, result.stdout + result.stderr

    def test_generated_test_passes_for_cdxml(self):
        """The generated regression test replays CDXML input, not raw SMILES."""
        with tempfile.TemporaryDirectory() as tmp:
            plate = FIXTURES / "plate_4_compounds.cdxml"
            ds = read_cdxml(plate).dataset
            REGISTRY.execute("sanitize", ds, {})
            test_path = export_test(
                ds, Path(tmp) / "test_pipeline.py", output_path=Path(tmp) / "out.csv"
            )
            result = subprocess.run(
                [sys.executable, "-m", "pytest", str(test_path), "-q"],
                capture_output=True,
                text=True,
                cwd=tmp,
            )
            assert result.returncode == 0, result.stdout + result.stderr
