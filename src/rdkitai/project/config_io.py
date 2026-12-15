"""Project configuration I/O: JSON, YAML, and TOML.

Read is schema-validated; a malformed or non-conforming file raises a clear,
actionable error instead of silently returning partial data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


class ConfigFormatError(ValueError):
    """Raised when a project config file is malformed or fails validation."""


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigFormatError(f"Cannot read config {path}: {exc}") from exc


def _write_text(path: Path, text: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise ConfigFormatError(f"Cannot write config {path}: {exc}") from exc


def _validate(data: Any, schema: dict[str, Any] | None, path: Path) -> Any:
    if schema is None:
        return data
    try:
        from jsonschema import validate

        validate(instance=data, schema=schema)
    except Exception as exc:
        raise ConfigFormatError(f"Config {path} failed validation: {exc}") from exc
    return data


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------
def read_json(path: str | Path, schema: dict[str, Any] | None = None) -> Any:
    p = Path(path)
    try:
        data = json.loads(_read_text(p))
    except json.JSONDecodeError as exc:
        raise ConfigFormatError(
            f"{p}: invalid JSON at line {exc.lineno} column {exc.colno}: {exc.msg}"
        ) from exc
    return _validate(data, schema, p)


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    _write_text(p, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# YAML
# ---------------------------------------------------------------------------
def read_yaml(path: str | Path, schema: dict[str, Any] | None = None) -> Any:
    p = Path(path)
    try:
        data = yaml.safe_load(_read_text(p))
    except yaml.YAMLError as exc:
        raise ConfigFormatError(f"{p}: invalid YAML: {exc}") from exc
    return _validate(data, schema, p)


def write_yaml(path: str | Path, data: Any) -> None:
    p = Path(path)
    _write_text(p, yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


# ---------------------------------------------------------------------------
# TOML
# ---------------------------------------------------------------------------
def read_toml(path: str | Path, schema: dict[str, Any] | None = None) -> Any:
    import tomllib

    p = Path(path)
    try:
        with open(p, "rb") as fh:
            data = tomllib.load(fh)
    except (tomllib.TOMLDecodeError, OSError) as exc:
        raise ConfigFormatError(f"{p}: invalid TOML: {exc}") from exc
    return _validate(data, schema, p)


def write_toml(path: str | Path, data: Any) -> None:
    import tomli_w

    p = Path(path)
    _write_text(p, tomli_w.dumps(data))


# ---------------------------------------------------------------------------
# Dispatch by extension
# ---------------------------------------------------------------------------
def read_config(path: str | Path, schema: dict[str, Any] | None = None) -> Any:
    """Read a config file, selecting the parser by extension."""
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return read_json(path, schema)
    if suffix in (".yaml", ".yml"):
        return read_yaml(path, schema)
    if suffix == ".toml":
        return read_toml(path, schema)
    raise ConfigFormatError(f"Unsupported config extension {suffix!r} for {path}")


def write_config(path: str | Path, data: Any) -> None:
    """Write a config file, selecting the writer by extension."""
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        write_json(path, data)
    elif suffix in (".yaml", ".yml"):
        write_yaml(path, data)
    elif suffix == ".toml":
        write_toml(path, data)
    else:
        raise ConfigFormatError(f"Unsupported config extension {suffix!r} for {path}")
