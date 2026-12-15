"""Emit a SKILL.md with valid YAML frontmatter per the Agent Skills standard."""

from __future__ import annotations

from pathlib import Path

import yaml


class SkillFrontmatterError(ValueError):
    """Raised when frontmatter does not meet the Agent Skills standard."""


def build_frontmatter(
    name: str,
    description: str,
    version: str = "1.0.0",
    extra: dict[str, object] | None = None,
) -> str:
    """Build a YAML frontmatter block for a skill.

    Enforces: non-empty ``name`` and ``description`` (≤ 1024 chars).
    """
    if not name.strip():
        raise SkillFrontmatterError("skill name must be non-empty")
    if not description.strip():
        raise SkillFrontmatterError("skill description must be non-empty")
    if len(description) > 1024:
        raise SkillFrontmatterError(
            f"skill description must be under 1024 chars, got {len(description)}"
        )

    frontmatter: dict[str, object] = {
        "name": name,
        "description": description,
        "version": version,
    }
    if extra:
        frontmatter.update(extra)

    return "---\n" + yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True) + "---\n"


def parse_frontmatter(text: str) -> dict[str, object]:
    """Parse a SKILL.md document's frontmatter into a dict."""
    if not text.startswith("---\n"):
        raise SkillFrontmatterError("frontmatter must start with '---' on the first line")
    end = text.find("\n---", 4)
    if end == -1:
        raise SkillFrontmatterError("unterminated frontmatter block")
    raw = text[4:end].strip()
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise SkillFrontmatterError(f"invalid frontmatter YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise SkillFrontmatterError("frontmatter must parse to a mapping")
    return data


def write_skill(
    folder: str | Path,
    name: str,
    description: str,
    body: str = "",
    version: str = "1.0.0",
    extra: dict[str, object] | None = None,
) -> Path:
    """Write a SKILL.md into *folder*.

    The skill ``name`` must match the folder's basename per the Agent Skills
    standard; this is enforced here.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    folder_name = folder.name
    if name != folder_name:
        raise SkillFrontmatterError(
            f"skill name {name!r} must match its folder name {folder_name!r}"
        )

    frontmatter = build_frontmatter(name, description, version=version, extra=extra)
    content = frontmatter + ("\n" + body.rstrip() + "\n" if body.strip() else "")
    path = folder / "SKILL.md"
    path.write_text(content, encoding="utf-8")
    return path
