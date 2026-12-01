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

`skills_mode` says how the named skills reach the run:

  `inject` (the default) puts every named skill's body into the prompt of
  every deciding stage, beside the task: explore, select, the region merge,
  candidate analysis, comparative analysis, exploit (on codex as well, since
  codex is sent the same prompts) and the closing call. The plan stage is
  left as it is: its job is to restate the task, and a skill is not part of
  the task.

  `select` makes the named skills a library the run chooses from, stage by
  stage. Once per task, after the plan and before the first round, one call
  is shown the task, the stages of the method (`STAGES`) and each skill's
  name and description -- not its body -- and returns a skill plan: for every
  stage, the skills to use there (any number, none included). From then on
  each stage carries only its own skills (`render_stage`). A stage that
  continues a conversation can still see an earlier stage's skills above it,
  so its block says those were for other stages and are not to be applied.
  The plan and its reason are logged as a `skills` trace event, so every task
  shows which skills it picked for which stage. `params.skills` is the
  library: list every skill the run may choose from.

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
MODES = ("inject", "select")


#: The deciding stages a `select` plan assigns skills to, with the line the
#: choosing call is shown for each. Every stage call is tagged with one of
#: these (the region merge counts as explore).
STAGES: dict[str, str] = {
    "explore": "survey the task, search to map the area, and propose hypotheses to test",
    "select": "choose which of the proposed hypotheses to test this round",
    "candidate_analysis": "test each chosen hypothesis by searching and reading the records",
    "comparative_analysis": "weigh the tested hypotheses against each other and gather evidence that tells them apart",
    "exploit": "decide for each tested hypothesis whether to keep it, refine it or set it aside",
    "finalize": "write the final answer from everything found",
}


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


def menu(skills: list[Skill]) -> str:
    """The library as `select` shows it: each skill's name and description,
    never its body, so the choice is made the way a person scans a list."""
    return "\n".join(f"- `{s.name}`: {s.description or '(no description)'}" for s in skills)


def stage_menu() -> str:
    """The stages as the choosing call is shown them."""
    return "\n".join(f"- `{name}`: {what}" for name, what in STAGES.items())


def render_stage(skills: list[Skill], stage: str) -> str:
    """The block one stage carries under `select`: the skills the plan gave
    this stage, or a line saying it has none. Either way it says that a skill
    seen earlier in the conversation belonged to another stage, because a
    stage that continues a conversation sees the earlier stages' messages."""
    head = [
        "**Skills for this stage**",
        "",
        (f"For the `{stage}` stage you chose these skills: apply them here."
         if skills else f"For the `{stage}` stage you chose no skills."),
        "Any other skill shown earlier in this conversation was chosen for a different stage: "
        "do not apply it here.",
    ]
    for s in skills:
        head += ["", f"### Skill: {s.name}", "", s.body]
    return "\n".join(head)


def pick(chosen: Any, offered: list[Skill]) -> tuple[list[Skill], list[str]]:
    """The offered skills a `select` call named, in library order, and the
    names it gave that the library does not have. A name is matched without
    regard to case, spaces or surrounding backticks; anything else is dropped,
    never guessed at."""
    def norm(x: Any) -> str:
        return str(x).strip().strip("`'\"").strip().lower()
    wanted = {norm(n) for n in _names(chosen) if norm(n)}
    by_name = {norm(s.name): s for s in offered}
    unknown = sorted(n for n in wanted if n not in by_name)
    return [s for s in offered if norm(s.name) in wanted], unknown


def check_mode(mode: Any) -> str:
    how = str(mode or "inject")
    if how not in MODES:
        raise ValueError(f"skills_mode must be one of {MODES}, not {how!r}")
    return how
