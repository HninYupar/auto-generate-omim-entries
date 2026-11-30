"""A library of skills: know-how a run is handed alongside its task.

A skill is a folder under `skills/` at the repository root holding a
`SKILL.md`: a short YAML front matter (`name`, `description`) and a body of
instructions in markdown.

    skills/
      literature-search/SKILL.md
      test-canary/SKILL.md

A config names the skills a run gets:

    params:
      skills: [literature-search]     # names of folders under skills/
      skills_dir: skills              # optional; relative to the repo root

`inject` (the only mode so far) puts every named skill's body into the prompt
of every deciding stage, beside the task: explore, select, the region merge,
candidate analysis, comparative analysis, exploit (on codex as well, since
codex is sent the same prompts) and the closing call. The plan stage is left
as it is: its job is to restate the task, and a skill is not part of the task.

A skill's text is part of what a run is, so `fingerprint` -- a hash of every
named skill's file -- goes into the config hash: editing a skill gives the
next run a new directory instead of resuming into the old one.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sheldon.core.io import REPO_ROOT

SKILL_FILE = "SKILL.md"
MODES = ("inject",)


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    path: Path

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()[:10]


def _names(raw: Any) -> list[str]:
    if raw is None or raw == "" or raw == []:
        return []
    if isinstance(raw, str):
        return [n.strip() for n in raw.split(",") if n.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(n).strip() for n in raw if str(n).strip()]
    raise ValueError(f"skills must be a list of names or a comma-separated string, not {raw!r}")


def library(skills_dir: str | Path | None = None) -> Path:
    path = Path(skills_dir) if skills_dir else Path("skills")
    return path if path.is_absolute() else REPO_ROOT / path


def parse(path: Path) -> Skill:
    """Read one SKILL.md: front matter between `---` lines, then the body."""
    text = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = text
    if text.startswith("---"):
        parts = text.split("\n---", 1)
        if len(parts) == 2:
            meta = yaml.safe_load(parts[0][3:]) or {}
            body = parts[1].split("\n", 1)[1] if "\n" in parts[1] else ""
    body = body.strip()
    if not body:
        raise ValueError(f"skill {path} has no instructions after its front matter")
    return Skill(
        name=str(meta.get("name") or path.parent.name),
        description=str(meta.get("description") or "").strip(),
        body=body,
        path=path,
    )


def load(names: Any, skills_dir: str | Path | None = None) -> list[Skill]:
    """The named skills, in the order named. A missing one is an error, never
    a silent skip: a run that asked for a skill and ran without it would be
    reported as the skill's result."""
    root = library(skills_dir)
    out = []
    for name in _names(names):
        path = root / name / SKILL_FILE
        if not path.is_file():
            have = sorted(p.parent.name for p in root.glob(f"*/{SKILL_FILE}")) if root.is_dir() else []
            raise FileNotFoundError(f"skill {name!r} not found at {path}; the library has {have}")
        out.append(parse(path))
    return out


def fingerprint(names: Any, skills_dir: str | Path | None = None) -> str:
    """One hash over the named skills' files, for the config hash."""
    skills = load(names, skills_dir)
    blob = "|".join(f"{s.name}@{s.digest}" for s in skills)
    return hashlib.sha256(blob.encode()).hexdigest()[:10] if blob else ""


def render(skills: list[Skill]) -> str:
    """The block a prompt carries: every skill's instructions under its name."""
    if not skills:
        return ""
    parts = [
        "**Skills**",
        "",
        "Apply these skills to this task, in this stage and every other.",
    ]
    for s in skills:
        parts += ["", f"### Skill: {s.name}", "", s.body]
    return "\n".join(parts)


def check_mode(mode: Any) -> str:
    how = str(mode or "inject")
    if how not in MODES:
        raise ValueError(f"skills_mode must be one of {MODES}, not {how!r}")
    return how
