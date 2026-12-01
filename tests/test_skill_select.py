"""`skills_mode: select`: the task plans, once and before the first round,
which skills from the library each stage uses; every stage then carries only
its own."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from sheldon.core import skills
from sheldon.core.llm import FakeLLM
from sheldon.methods.sheldon import stages
from sheldon.methods.sheldon.prompts import render
from sheldon.methods.sheldon.run import Run
from sheldon.methods.sheldon.schemas import SkillPlanOut


def write(root, name, body, desc):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {desc}\n---\n{body}\n", encoding="utf-8")


@pytest.fixture
def lib(tmp_path):
    write(tmp_path, "search", "BODY-SEARCH: build queries from concepts.", "How to search a database thoroughly.")
    write(tmp_path, "screen", "BODY-SCREEN: include when unsure.", "How to decide which papers belong.")
    write(tmp_path, "genes", "BODY-GENES: one gene, many disorders.", "How genetic-disease literature is named.")
    return tmp_path


class _Budget:
    def __init__(self) -> None:
        self.charged = 0

    def charge(self, usage: Any) -> None:
        self.charged += 1


def make_run(lib, reply: Any, mode: str = "select") -> tuple[Run, list, FakeLLM]:
    events: list[tuple[str, dict]] = []
    llm = FakeLLM(responder=lambda prompt, schema: reply)
    ctx = SimpleNamespace(llm=llm, budget=_Budget(),
                          trace=SimpleNamespace(log=lambda kind, **kw: events.append((kind, kw))))
    params = {"skills": ["search", "screen", "genes"], "skills_dir": str(lib), "skills_mode": mode}
    run = Run(ctx=ctx, task=SimpleNamespace(id="t", question="Find papers on DISEASE-X."),
              param=lambda k, d=None: params.get(k, d))
    return run, events, llm


PLAN = SkillPlanOut(explore=["search"], select=[], candidate_analysis=["search", "screen"],
                    comparative_analysis=["screen"], exploit=[], finalize=["Screen", "made-up"],
                    reason="search early, screen late")


# -- the library helpers -----------------------------------------------------------

def test_select_is_a_mode():
    assert skills.check_mode("select") == "select"
    assert skills.check_mode(None) == "inject"


def test_menu_shows_descriptions_never_bodies(lib):
    m = skills.menu(skills.load(["search", "screen"], lib))
    assert "`search`: How to search a database thoroughly." in m
    assert "BODY-" not in m


def test_the_plan_has_a_field_for_every_stage():
    assert set(skills.STAGES) == set(SkillPlanOut.model_fields) - {"reason"}
    assert all(f"`{s}`" in skills.stage_menu() for s in skills.STAGES)


def test_pick_keeps_library_order_and_drops_unknown_names(lib):
    offered = skills.load(["search", "screen", "genes"], lib)
    got, unknown = skills.pick(["Genes", " `search` ", "made-up"], offered)
    assert [s.name for s in got] == ["search", "genes"]
    assert unknown == ["made-up"]


# -- the plan, end to end on a stub run ----------------------------------------------

def test_before_choosing_no_stage_carries_a_skill(lib):
    run, _, _ = make_run(lib, PLAN)
    assert all(run.skills_block(s) == "" for s in skills.STAGES)


def test_each_stage_carries_only_its_own_skills(lib):
    run, events, llm = make_run(lib, PLAN)
    asyncio.run(stages.choose_skills(run))
    assert run.chosen_skills["explore"] == ["search"]
    assert run.chosen_skills["candidate_analysis"] == ["search", "screen"]
    assert run.chosen_skills["finalize"] == ["screen"]          # "Screen" matched, "made-up" dropped

    def has(stage):
        b = run.skills_block(stage)
        return {n for n, mark in (("search", "BODY-SEARCH"), ("screen", "BODY-SCREEN"),
                                  ("genes", "BODY-GENES")) if mark in b}
    assert has("explore") == {"search"}
    assert has("candidate_analysis") == {"search", "screen"}
    assert has("comparative_analysis") == {"screen"}
    assert has("finalize") == {"screen"}
    assert has("select") == set() and has("exploit") == set()
    # a stage with none still says so, and that earlier skills were for other stages
    assert "you chose no skills" in run.skills_block("select")
    assert "do not apply it here" in run.skills_block("select")
    assert "### Skill:" not in run.skills_block("select")
    # the choosing call saw the task, the stages and the menu, not the bodies
    p = llm.prompts[0]
    assert "DISEASE-X" in p and "`candidate_analysis`" in p and "`search`" in p and "BODY-" not in p
    (_, ev), = [e for e in events if e[0] == "skills"]
    assert ev["mode"] == "select" and ev["plan"] == run.chosen_skills
    assert ev["unknown"] == ["made-up"] and ev["reason"] == "search early, screen late"
    assert run.ctx.budget.charged == 1


def test_the_task_situation_carries_the_stage_block(lib):
    run, _, _ = make_run(lib, PLAN)
    run.situation = lambda: "THE TASK"
    asyncio.run(stages.choose_skills(run))
    assert run.situation_with_skills("explore").startswith("THE TASK\n\n**Skills for this stage**")
    assert "BODY-SEARCH" in run.situation_with_skills("explore")
    assert "BODY-SEARCH" not in run.situation_with_skills("comparative_analysis")


def test_an_unknown_stage_is_an_error(lib):
    run, _, _ = make_run(lib, PLAN)
    asyncio.run(stages.choose_skills(run))
    with pytest.raises(ValueError, match="unknown stage"):
        run.skills_block("planning")


def test_an_empty_plan_leaves_every_stage_without_skills(lib):
    run, events, _ = make_run(lib, "not json")      # FakeLLM fills an empty plan
    asyncio.run(stages.choose_skills(run))
    assert run.chosen_skills == {s: [] for s in skills.STAGES}
    assert all("### Skill:" not in run.skills_block(s) for s in skills.STAGES)


def test_the_plan_is_made_once(lib):
    run, _, llm = make_run(lib, PLAN)
    asyncio.run(stages.choose_skills(run))
    asyncio.run(stages.choose_skills(run))
    assert len(llm.prompts) == 1


def test_inject_mode_is_unchanged(lib):
    run, _, llm = make_run(lib, PLAN, mode="inject")
    asyncio.run(stages.choose_skills(run))
    assert llm.prompts == [] and run.chosen_skills is None
    blocks = {run.skills_block(s) for s in [None, *skills.STAGES]}
    assert len(blocks) == 1                           # every stage the same block, as before
    (block,) = blocks
    assert all(b in block for b in ("BODY-SEARCH", "BODY-SCREEN", "BODY-GENES"))
    assert block.startswith("**Skills**")


@pytest.mark.parametrize("name,ctx", [
    ("session_select", dict(k=2, candidates=["h1"], kept=[], h_space=True, hypotheses="", observations="")),
])
def test_a_session_turn_shows_its_stage_block_only_when_given(name, ctx):
    plain = render(name, **ctx, tools=True).user
    assert render(name, **ctx, tools=True, stage_skills="").user == plain
    shown = render(name, **ctx, tools=True, stage_skills="**Skills for this stage**\n\nBLOCK").user
    assert shown.startswith("Next stage: select.\n\n**Skills for this stage**\n\nBLOCK\n")


def test_library_configs_select_from_all_three():
    from sheldon.core.config import Config
    for split in ("training", "evaluation"):
        c = Config.load(f"configs/omim/{split}/omim_skill_library.yaml")
        assert c.params["skills_mode"] == "select"
        assert c.params["skills"] == ["literature-search", "screening", "rare-disease-genetics"]
        assert c.params["benchmark_opts"]["prompt"] == "minimal"
        assert c.max_usd == 1.0
        skills.load(c.params["skills"])
