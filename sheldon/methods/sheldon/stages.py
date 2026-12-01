"""The stages that decide: plan, explore, select, comparative analysis, exploit,
finalize.

Each stage is two functions: `*_step(run)` builds the call, and `apply_*(run,
out, retrievals)` folds its answer into the state. The mode decides how the
call is made -- on its own (`staged`) or as a turn of the round's
conversation (`session`) -- and nothing here knows which.

CandidateAnalysis is a stage of its own, in `candidate_analysis.py`: it runs as sub-agents in
both modes.
"""

from __future__ import annotations

import json
from typing import Any

from sheldon.core import skills as skill_lib
from sheldon.core.probes import Retrieval
from sheldon.core.types import Usage
from sheldon.methods.base import answer_format_hint
from sheldon.methods.retrievals import has_retrievals, render_retrievals
from sheldon.methods.sheldon.prompts import render
from sheldon.methods.sheldon.run import Run, Step
from sheldon.methods.sheldon.schemas import (
    SkillPlanOut,
    SUBMIT_FINAL,
    SUBMIT_MERGES,
    SUBMIT_SELECTION,
    EvidenceOut,
    ExploreOut,
    FinalOut,
    MergeOut,
    ObservationDraft,
    PlanOut,
    ReviseOut,
    SelectOut,
    evidence_schema,
    explore_schema,
    revise_schema,
)
from sheldon.methods.sheldon.state import PENDING, SHELVED, TESTED

# -- plan ---------------------------------------------------------------------


async def plan(run: Run) -> Usage:
    """Split the statement into the problem and the form of the answer. A split
    whose situation is empty or implausibly short is rejected and the whole
    statement stands."""
    if not run.param("plan", True):
        return Usage()
    ctx = run.ctx
    prompt = render("plan", question=run.task.question)
    res = await ctx.llm.complete(prompt.user, system=prompt.system, schema=PlanOut, tag="plan")
    ctx.budget.charge(res.usage)
    out: PlanOut | None = res.parsed
    floor = min(int(run.param("plan_min_chars", 120)), len(run.task.question))
    ok = bool(out and len(out.situation.strip()) >= floor)
    if ok:
        run.plan = out
    ctx.trace.log("plan", accepted=ok, requirements=list(out.requirements)[:12] if out else [])
    return res.usage


# -- choosing skills (`skills_mode: select`) --------------------------------------

CHOOSE_SKILLS_SYSTEM = """You plan which skills to use at each stage of a task, before any work on it begins.

A skill is a short set of written instructions on how to do one kind of work well. The work goes through the stages listed below, each with its own job. For every stage, the skills you choose for it are added to your instructions at that stage only; a skill you choose for no stage is not seen again.

- Read the task, the stages and each skill's description.
- For each stage, choose the skills whose guidance fits that stage's job. A skill can be used at several stages, and different stages can use different skills.
- Leave a skill out of a stage where it does not fit or would add nothing.
- A stage may have any number of skills, all of them, or none.
- Give each name exactly as it is listed."""


async def choose_skills(run: Run) -> Usage:
    """`skills_mode: select`: once per task, before the first round, show the
    task, the stages and the library -- each skill's name and description --
    and take back a skill plan: the skills for each stage. `Run.skills_block`
    gives every stage its own from then on. A name the library does not have
    is dropped and logged. A failed or empty call leaves every stage with no
    skills, which the trace records."""
    if skill_lib.check_mode(run.param("skills_mode", "inject")) != "select":
        return Usage()
    if run.chosen_skills is not None:  # chosen already (a resumed task)
        return Usage()
    offered = skill_lib.load(run.param("skills", None), run.param("skills_dir", None))
    if not offered:
        run.chosen_skills = {stage: [] for stage in skill_lib.STAGES}
        return Usage()
    ctx = run.ctx
    user = (
        "## Task\n\n"
        f"{run.task.question}\n\n"
        "## Stages\n\n"
        f"{skill_lib.stage_menu()}\n\n"
        "## Skills available\n\n"
        f"{skill_lib.menu(offered)}\n\n"
        "For each stage, which of these skills will you use?"
    )
    res = await ctx.llm.complete(user, system=CHOOSE_SKILLS_SYSTEM, schema=SkillPlanOut,
                                 tag="choose_skills")
    ctx.budget.charge(res.usage)
    out: SkillPlanOut | None = res.parsed
    plan: dict[str, list[str]] = {}
    unknown: set[str] = set()
    for stage in skill_lib.STAGES:
        chosen, bad = skill_lib.pick(getattr(out, stage, []) if out else [], offered)
        plan[stage] = [k.name for k in chosen]
        unknown.update(bad)
    run.chosen_skills = plan
    digests = {k.name: k.digest for k in offered}
    ctx.trace.log("skills", mode="select",
                  offered=[k.name for k in offered],
                  digests=digests,
                  plan=plan,
                  unknown=sorted(unknown), reason=(out.reason if out else ""),
                  parsed=out is not None)
    return res.usage


# -- the observation-space switches ----------------------------------------------

#: `observations`: `shared` (one list every stage reads) or `attached` (each
#: observation lives only under the hypothesis it judges).
OBSERVATION_MODES = ("shared", "attached")


def configure_observations(run: Run) -> None:
    """Stamp `observations` and `observation_regions` on the state, and check
    `explore_looks`. Called after any resume, which replaces the state. A value
    outside the allowed ones is an error, so a typo cannot run the full method
    under an ablation's name."""
    how = str(run.param("observations", "shared"))
    if how not in OBSERVATION_MODES:
        raise ValueError(f"sheldon: observations must be shared or attached, not {how!r}")
    flags = {}
    for name in ("observation_regions", "hypothesis_regions", "explore_looks", "explore_look_instruction"):
        value = run.param(name, True)
        if not isinstance(value, bool):
            raise ValueError(f"sheldon: {name} must be true or false, not {value!r}")
        flags[name] = value
    run.state.attached = how == "attached"
    run.state.o_space = flags["observation_regions"]
    run.state.h_space = flags["hypothesis_regions"]
    if run.param("explore_sources", False) and not run.state.h_space:
        raise ValueError("sheldon: explore_sources names regions as a source; it needs hypothesis_regions")
    if run.state.attached or not all(flags.values()):
        run.ctx.trace.log("ablation", observations=how, **flags)


def spaces(run: Run) -> tuple[str, ...]:
    """The maps the run keeps: both by default, one without the other's
    switch (`hypothesis_regions`, `observation_regions`), or none."""
    s = run.state
    return tuple(space for space, on in (("h", s.h_space), ("o", s.o_space)) if on)


def explore_looks(run: Run) -> bool:
    """`explore_looks: false`: explore is offered no tools and proposes from
    the state alone; the prompt's line telling it to look goes with them."""
    return bool(run.param("explore_looks", True))


def explore_look_instruction(run: Run) -> bool:
    """`explore_look_instruction: false`: explore keeps its tools, but its
    prompt no longer tells it to look at the environment before it proposes.
    Read against `explore_looks: false`, which removes both, the pair separates
    being able to look from being told to."""
    return bool(run.param("explore_look_instruction", True))


# -- explore ------------------------------------------------------------------


def _stagnating(run: Run) -> bool:
    return run.state.stagnating(int(run.param("stagnation_rounds", 2)))


def eligible(run: Run) -> list:
    return run.state.eligible(run.round, int(run.param("set_aside_cooldown", 3)), _stagnating(run))


def region_limit(run: Run) -> int | None:
    """`max_regions` per space, or None for no cap. Stamped on the state so
    every place that files an item under a region sees the same cap."""
    raw = run.param("max_regions", 10)
    limit = None if raw in (None, 0, "", False) else int(raw)
    run.state.region_limit = limit
    return limit


def merge_needed(run: Run) -> list[str]:
    """The spaces whose map is full, so explore could not open a region."""
    region_limit(run)
    return [space for space in spaces(run) if run.state.full(space)]


def merge_step(run: Run, spaces: list[str]) -> Step:
    """One call before explore, with the model's whole attention on the map:
    which regions have turned out to mean the same thing, or gone nowhere,
    and what to fold them into. The model decides what merges; the harness
    only applies it and keeps the history."""
    s = run.state
    ctx = dict(
        run.base_context("explore"), spaces=spaces, limit=s.region_limit, o_space=s.o_space, h_space=s.h_space,
        h_regions=s.render_regions("h") if s.h_space else "", o_regions=s.render_regions("o"),
        hypotheses=s.render_hypotheses(), observations=s.render_observations(),
    )
    return Step("merge_regions", ctx, MergeOut, SUBMIT_MERGES, "merge",
                steps=int(run.param("merge_probe_calls", 0)))


def apply_merge(run: Run, out: MergeOut | None, spaces: list[str]) -> dict[str, Any]:
    s, r = run.state, run.round
    merged, refused = [], []
    for d in (out.merges if out else []):
        ok, why = s.merge_regions(d.space, d.members, d.name, d.axis, d.description, d.why, r)
        (merged if ok else refused).append(f"{d.space}: {why}")
    still_full = [space for space in spaces if s.full(space)]
    result = dict(round=r, merged=merged, refused=refused, still_full=still_full)
    run.ctx.trace.log("merge.done", **result)
    return result


def explore_proposes(run: Run) -> bool:
    """`explore_new: first_round` has explore open the working set in round 1
    and add nothing to it after -- no new hypotheses, no revivals. New claims
    then come only from the candidate analyses' revisions and exploit's
    `refine`. Explore still runs every round: it opens the session's
    conversation, extends the maps and queries the record."""
    how = str(run.param("explore_new", "every_round"))
    if how not in ("every_round", "first_round"):
        raise ValueError(f"sheldon: explore_new must be every_round or first_round, not {how!r}")
    return how == "every_round" or run.round == 1


def explore_seeing(run: Run) -> bool:
    """`explore_observations: true`: explore files what it saw, as provisional
    observations. Only where it looks, and not under `observations: attached`,
    where an observation lives under the hypothesis it judges."""
    return (bool(run.param("explore_observations", False)) and explore_looks(run)
            and not run.state.attached)


def explore_step(run: Run) -> Step:
    s, first = run.state, run.round == 1
    region_limit(run)
    n = int(run.param("n_initial", 5) if first else run.param("n_explore", 3))
    propose = explore_proposes(run)
    ctx = dict(
        run.base_context("explore"), first=first, n=n, propose=propose, limit=s.region_limit,
        full=[space for space in spaces(run) if s.full(space)], o_space=s.o_space, h_space=s.h_space,
        h_regions=s.render_regions("h") if s.h_space else "", o_regions=s.render_regions("o"),
        hypotheses=s.render_hypotheses(), observations=s.render_observations(),
        evidence=s.render_evidence(s.tested_by_round.get(run.round - 1, [])),
        # `explore_sources`: from round 2, the message ends by naming where
        # the round's hypotheses come from -- observations no hypothesis
        # covers, new or untested regions, and combinations -- in place of
        # the least-explored-region and must-combine lines.
        sources=bool(run.param("explore_sources", False)) and not first and propose,
        eligible="\n".join(s.render_hypothesis(h) for h in eligible(run)) if propose else "",
        distinct="\n".join(s.render_hypothesis(h) for h in s.distinct_on_parts()
                           if h not in eligible(run)) if propose else "",
    )
    seeing = explore_seeing(run)
    ctx["seeing"] = seeing
    ctx["look_line"] = explore_look_instruction(run)
    schema, tool = explore_schema(s.o_space, seeing, s.h_space)
    if not explore_looks(run):
        ctx["tools"] = False
        return Step("explore", ctx, schema, tool, "explore", steps=0, tools=False)
    return Step("explore", ctx, schema, tool, "explore",
                steps=int(run.param("explore_probe_calls", 8)))


def apply_explore(run: Run, out: ExploreOut | None, _retrievals: list[Retrieval]) -> dict[str, Any]:
    s, r = run.state, run.round
    out = out or ExploreOut()
    regions: dict[str, list[str]] = {"added": [], "folded": [], "full": []}
    replaced = []
    for space, drafts in (("h", getattr(out, "hypothesis_regions", [])), ("o", getattr(out, "observation_regions", []))):
        for d in (drafts if space in spaces(run) else []):
            if d.replaces_axis.strip() and d.axis.strip():
                if s.replace_axis(space, d.replaces_axis, d.axis):
                    replaced.append(f"{d.replaces_axis}->{d.axis}")
            verdict = s.add_region(space, d.axis, d.name, d.description, r)
            if verdict in regions:
                regions[verdict].append(f"{space}: {d.name}")
    dropped = 0
    if not explore_proposes(run):
        # Enforced here, not left to the prompt: whatever it proposed or revived
        # anyway is recorded and discarded.
        dropped = len(out.hypotheses) + len(out.revive)
        out = out.model_copy(update={"hypotheses": [], "revive": []})
    added, dupes = [], []
    for d in out.hypotheses:
        h = s.add(d.statement, d.rationale, getattr(d, "region", ""), r)
        (added if h else dupes).append(h.id if h else d.statement[:80])
    allowed = {h.id for h in eligible(run)}
    revived, refused = [], []
    for hid in out.revive:
        h = s.hypotheses.get(hid.strip())
        if h is not None and h.id in allowed:
            s.revive(h, r)
            revived.append(h.id)
        else:
            refused.append(hid)
    # What explore saw: filed with no verdict, so nothing counts it as support.
    seen = []
    if not s.attached:
        for d in getattr(out, "observations", None) or []:
            o = s.observe(d.content, getattr(d, "region", ""), [x for x in d.sources if x.strip()], r, "explore")
            if o is not None:
                seen.append(o.id)
    result = dict(round=r, added=added, duplicates=dupes, revived=revived, revive_refused=refused,
                  dropped_not_proposing=dropped, **({"seen": seen} if seen else {}),
                  regions_added=regions["added"], regions_folded=regions["folded"],
                  regions_refused_full=regions["full"], axes_replaced=replaced,
                  unplaced={space: s.unplaced(space) for space in ("h", "o")})
    run.ctx.trace.log("explore.done", **result)
    return result


# -- select -------------------------------------------------------------------


def select_needed(run: Run) -> bool:
    """Round 1 tests everything explore opened; later rounds choose only when
    there are more candidates than slots. Kept hypotheses never take a slot."""
    return run.round > 1 and len(run.state.of(PENDING)) > int(run.param("select_k", 5))


def select_step(run: Run) -> Step:
    s = run.state
    ctx = dict(
        run.base_context("select"), k=int(run.param("select_k", 5)), h_space=s.h_space,
        h_regions=s.render_regions("h") if s.h_space else "",
        candidates=s.render_hypotheses((PENDING,)), kept=s.render_hypotheses((TESTED,)),
        observations=s.render_observations(),
    )
    return Step("select", ctx, SelectOut, SUBMIT_SELECTION, "select", steps=int(run.param("select_probe_calls", 2)))


def apply_select(run: Run, out: SelectOut | None) -> list[str]:
    """Keep what was chosen, capped; shelve every other candidate. A choice that
    names no candidate falls back to the newest ones."""
    s, k = run.state, int(run.param("select_k", 5))
    pending = s.of(PENDING)
    ids = {h.id for h in pending}
    chosen = [hid for hid in dict.fromkeys(out.chosen if out else []) if hid in ids][:k]
    by = "model"
    if not chosen:
        chosen, by = [h.id for h in sorted(pending, key=lambda h: -h.born)][:k], "fallback"
    for h in pending:
        if h.id not in chosen:
            s.shelve(h, f"not selected in round {run.round}", run.round)
    run.ctx.trace.log("select.done", round=run.round, chosen=chosen, by=by,
                      reasoning=(out.reasoning if out else "")[:600])
    return chosen


# -- comparative analysis ----------------------------------------------------------------


def comparative_analysis_enabled(run: Run) -> bool:
    """`comparative_analysis: false` runs each round as explore -> select ->
    candidate analyses -> exploit, exploit working from the candidate
    analyses' observations alone."""
    return bool(run.param("comparative_analysis", True))


def resumed_targets(run: Run) -> list[str]:
    """What the first round after a resume tests when nothing is pending.

    A finished run leaves no pending claim -- every one is tested or shelved --
    so a continuation depends on explore proposing something new, and explore is
    looking at the table it wrote last time: its proposals can all fold as
    duplicates and the round end `nothing_to_test`. The claims that earned their
    place are the ranked leaders, and a local loop starts from the hypothesis's
    own artifact, so re-testing them continues the work rather than restating
    it. Only the first resumed round: after that a dry round means
    what it has always meant.
    """
    if not run.resumed or run.round != run.resumed + 1:
        return []
    k = int(run.param("select_k", 5))
    chosen = [h.id for h in run.state.ranked()[:k] if h.artifact]
    run.ctx.trace.log("resume.targets", round=run.round, chosen=chosen)
    return chosen


def comparative_analysis_step(run: Run) -> Step:
    s = run.state
    ctx = dict(
        run.base_context("comparative_analysis"), o_regions=s.render_regions("o"), o_space=s.o_space,
        hypotheses=s.render_hypotheses((TESTED,)), observations=s.render_observations(),
        split=exploit_split(run),
    )
    schema, tool = evidence_schema(s.o_space)
    return Step("comparative_analysis", ctx, schema, tool, "comparative_analysis",
                steps=int(run.param("comparative_analysis_probe_calls", 10)))


def file_observations(run: Run, drafts: list[ObservationDraft], retrievals: list[Retrieval],
                      origin: str, default_hypothesis: str = "") -> list[str]:
    """File a stage's observations; one that cites nothing is taken to rest on
    the stage's own retrievals, and a verdict naming no hypothesis is on
    `default_hypothesis` where there is one. Under `observations: attached` a
    finding judged against several hypotheses is filed once per hypothesis,
    and one with no verdict goes to `default_hypothesis` or is dropped; both
    are logged so the switch's effect can be counted."""
    own = [r.id for r in retrievals]
    filed = []
    split = dropped = 0
    for d in drafts:
        verdicts = []
        for v in d.verdicts:
            hid = v.hypothesis.strip() or default_hypothesis
            verdicts.append({"hypothesis": hid, "relation": v.relation, "why": v.why})
        found, extra = run.state.observe_all(d.content, getattr(d, "region", ""),
                                             [x for x in d.sources if x.strip()] or own,
                                             run.round, origin, verdicts, owner=default_hypothesis)
        split += extra
        dropped += not found and bool(d.content.strip())
        filed += [o.id for o in found]
    if run.state.attached and (split or dropped):
        run.ctx.trace.log("observe.attached", round=run.round, origin=origin, drafts=len(drafts),
                          filed=len(filed), split_copies=split, dropped=dropped)
    return filed


def apply_comparative_analysis(run: Run, out: EvidenceOut | None, retrievals: list[Retrieval]) -> list[str]:
    filed = file_observations(run, (out.observations if out else []), retrievals, "global_test")
    run.ctx.trace.log("comparative_analysis.done", round=run.round, observations=filed,
                      summary=(out.summary if out else "")[:600])
    return filed


# -- exploit -------------------------------------------------------------------


def exploit_step(run: Run) -> Step:
    s = run.state
    ctx = dict(run.base_context("exploit"), hypotheses=s.render_hypotheses((TESTED,)),
               observations=s.render_observations(), attached=s.attached,
               evidence=s.render_evidence([h.id for h in s.of(TESTED)]))
    split = exploit_split(run)
    ctx["split"] = split
    return Step("exploit", ctx, *revise_schema(split), "exploit", steps=int(run.param("exploit_probe_calls", 4)))


def exploit_split(run: Run) -> bool:
    """`exploit_split: true` adds the `split` decision: a claim that joins
    several is broken into its parts, the refuted part set aside with what
    refuted it and the rest tested as hypotheses of their own."""
    return bool(run.param("exploit_split", False))


def apply_exploit(run: Run, out: ReviseOut | None) -> dict[str, list[str]]:
    """One decision per tested hypothesis; one the stage left out is kept.
    A refinement is a sibling and the parent is shelved behind it, so it can
    still be recovered and still ranks at the end."""
    s, r = run.state, run.round
    done: dict[str, list[str]] = {"keep": [], "repair": [], "refine": [], "shelve": []}
    decided = set()
    for op in (out.ops if out else []):
        h = s.hypotheses.get(op.hypothesis.strip())
        if h is None or h.status != TESTED or h.id in decided:
            continue
        decided.add(h.id)
        kind = op.op
        if kind == "repair" and not run.executable():
            kind = "keep"
        if kind == "repair":
            s.request_repair(h, op.rationale or "repair requested", r)
        elif kind == "split":
            # Fewer than two parts is no split; the claim stands as it was.
            parts = [p for p in (getattr(op, "parts", None) or []) if p.statement.strip()]
            made, refuted = [], []
            for p in (parts if len(parts) >= 2 else []):
                child = s.refine(h, p.statement, p.why or op.rationale, r)
                if child is None:
                    continue
                made.append(child.id)
                if p.refuted:
                    refuted.append(child.id)
                    s.shelve(child, f"the part of {h.id} the evidence refutes: {p.why or op.rationale}", r)
            if len(made) < 2:
                kind = "keep"
            else:
                leader = s.leader()
                if leader is None or leader.id != h.id:
                    s.shelve(h, f"split into {', '.join(made)}", r)
                run.ctx.trace.log("exploit.split", round=r, hypothesis=h.id, parts=made, refuted=refuted)
        elif kind == "refine":
            child = s.refine(h, op.statement, op.rationale, r)
            leader = s.leader()
            if child is None:
                kind = "keep"
            elif leader is None or leader.id != h.id:
                # The leader stays live beside its refinement, which has to beat it.
                s.shelve(h, f"refined into {child.id}", r)
        elif kind == "shelve" and s.leader() is not None and s.leader().id == h.id:
            # The run's best stays live: shelving it leaves the next round
            # nothing to build on.
            kind = "keep"
            run.ctx.trace.log("exploit.kept_leader", round=r, hypothesis=h.id, rationale=op.rationale[:300])
        elif kind == "shelve":
            s.shelve(h, op.rationale or "shelved by revise", r)
        done.setdefault(kind, []).append(h.id)
    done["keep"] += [h.id for h in s.of(TESTED) if h.id not in decided]
    run.ctx.trace.log("exploit.done", round=r, **done)
    return done


# -- finalize -----------------------------------------------------------------


#: How finalize is asked (`params.finalize`). `ranked`: the state best first --
#: by score, then supports minus refutes -- with the observations and their
#: verdicts, and an index of the retrievals with as much content as fits.
#: `evidence`: the task statement as the benchmark gives it, the hypotheses in
#: no order, the observations, and everything retrieved, in full. `ranked`
#: unless a config says otherwise.
FINALIZE_MODES = ("ranked", "evidence")

#: The most evidence, in characters, the `evidence` finalize is shown whole.
EVIDENCE_CHARS = 100_000


def finalize_retrievals(run: Run) -> bool:
    """`finalize_retrievals: false` shows the closing call the hypotheses and
    the observations only: no index of the run's retrievals (`ranked`) and no
    retrieved results (`evidence`). On a benchmark whose retrievals are the
    loops' own scratch work -- ARC's are `run_python` printouts of half-built
    grids -- they are most of the prompt and none of the answer."""
    value = run.param("finalize_retrievals", True)
    if not isinstance(value, bool):
        raise ValueError(f"sheldon: finalize_retrievals must be true or false, not {value!r}")
    return value


def final_step(run: Run) -> Step:
    how = str(run.param("finalize", "ranked"))
    if how not in FINALIZE_MODES:
        raise ValueError(f"sheldon: unknown finalize {how!r}; use one of {FINALIZE_MODES}")
    if how == "evidence":
        return final_evidence_step(run)
    s = run.state
    question = run.situation()
    deliverable, hint = run.deliverable(), answer_format_hint(run.ctx)
    if deliverable and deliverable.strip() != hint.strip():
        question = f"{question}\n\n{deliverable}"
    if run.skills_block("finalize"):
        question = f"{question}\n\n{run.skills_block('finalize')}"
    record = run.visible_record()
    ranked = s.ranked()
    ctx = dict(
        run.base_context("finalize"), question=question, answer_hint=hint, requirements=run.requirements(),
        hypotheses="\n".join(s.render_hypothesis(h) for h in ranked) or s.render_hypotheses((PENDING, TESTED, SHELVED)),
        observations=s.render_observations(),
        # Attached: the closing call sees only the evidence on the hypotheses,
        # so the run's retrieval record -- the shared list in raw form -- goes.
        # `finalize_retrievals: false` leaves it out of the full method too.
        retrievals=(render_retrievals(record)
                    if has_retrievals(record) and not s.attached and finalize_retrievals(run) else ""),
        show_retrievals=finalize_retrievals(run) and not s.attached,
        program=bool(run.param("finalize_program", False)),
    )
    return Step("finalize", ctx, FinalOut, SUBMIT_FINAL, "finalize",
                steps=int(run.param("finalize_probe_calls", 6)), required=True)


def final_evidence_step(run: Run) -> Step:
    """Finalize from the evidence, with nothing ranked.

    Without a score, `ranked` orders the hypotheses by supports minus refutes,
    and a claim that restates the findings is never refuted, so it comes
    first; its retrievals are an index with what content fits, and the task
    reaches it as the plan's copy, with the answer format apart in the system
    prompt. Here the task is the statement a direct baseline is asked (the
    question and the benchmark's answer format, verbatim), then the hypotheses
    in the order they were proposed -- statements only, no status, counts or
    verdicts -- then what the investigation filed, content only, in the order
    filed (a verdict names a hypothesis by an id this list does not show, and
    the verdicts are what `ranked` counts), then every distinct result the run
    retrieved.
    """
    s = run.state
    task = f"{run.task.question}\n\n{answer_format_hint(run.ctx)}".strip()
    if run.skills_block("finalize"):
        task = f"{task}\n\n{run.skills_block('finalize')}"
    if s.attached:
        return final_attached_step(run, task)
    statements = [h.statement.strip() for h in s.hypotheses.values() if h.statement.strip()]
    observations = [o.content.strip() for o in s.visible() if o.content.strip()]
    shown = finalize_retrievals(run)
    evidence, stats = render_retrieved(run) if shown else ("", {"results": 0, "retrievals": "off"})
    run.ctx.trace.log("finalize.context", how="evidence", hypotheses=len(statements),
                      observations=len(observations), **stats)
    ctx = dict(run.base_context("finalize"), task=task, evidence=evidence,
               hypotheses="\n".join(f"- {x}" for x in statements),
               observations="\n".join(f"- {x}" for x in observations), show_retrievals=shown)
    return Step("finalize_evidence", ctx, FinalOut, SUBMIT_FINAL, "finalize",
                steps=int(run.param("finalize_probe_calls", 6)), required=True)


def final_attached_step(run: Run, task: str) -> Step:
    """`finalize: evidence` under `observations: attached`: the task statement
    as the benchmark gives it, then every hypothesis in the order proposed with
    the content of what was filed on it (no status, counts or verdicts, as the
    shared arm shows hypotheses) -- and nothing else. The retrieval record is
    the shared list in raw form, so it is left out: the closing call sees what
    the investigation attached to hypotheses, as every other stage does."""
    s = run.state
    blocks = [s.render_attached_plain(h) for h in s.hypotheses.values() if h.statement.strip()]
    evidence = "\n".join(blocks) or "(no hypotheses)"
    run.ctx.trace.log("finalize.context", how="evidence-attached", hypotheses=len(blocks),
                      observations=len(s.visible()), chars=len(evidence))
    ctx = dict(run.base_context("finalize"), task=task, evidence=evidence, hypotheses="", observations="",
               attached=True)
    return Step("finalize_evidence", ctx, FinalOut, SUBMIT_FINAL, "finalize",
                steps=int(run.param("finalize_probe_calls", 6)), required=True)


def _probe_names(spec: Any) -> set[str]:
    """The names in a `params.probes` spec: names, or {name: kwargs} objects."""
    out = set()
    for item in spec or []:
        if isinstance(item, str):
            out.add(item)
        elif isinstance(item, dict):
            out.update(str(k) for k in item)
    return out


def _call(name: str, arguments: dict[str, Any]) -> str:
    args = ", ".join(f"{k}={json.dumps(v, default=str, ensure_ascii=False)}"
                     for k, v in sorted(arguments.items()))
    return f"{name}({args})"


def render_retrieved(run: Run) -> tuple[str, dict[str, int]]:
    """Every distinct result the run retrieved, in full.

    Only the task's own tools: the generic probes the config adds to every run
    (`params.probes` -- the shell, the web) are left out, since what an agent
    ran in a shell is not the task's record. Failed calls are left out and a
    result seen before is shown once. Results are grouped by tool, in the order
    the benchmark offers its tools, and in the order retrieved within a tool.
    `EVIDENCE_CHARS` bounds the whole: results are kept whole until it is
    reached, the rest named by query.
    """
    tools = getattr(run.ctx, "tools", None)
    offered = list(getattr(tools, "probes", {}) or {})
    rank = {name: i for i, name in enumerate(offered)}
    excluded = _probe_names(run.param("probes", None))
    seen: set[str] = set()
    groups: dict[str, list[tuple[str, str]]] = {}
    left_out = failed = repeated = 0
    for r in run.visible_record():
        name = str(getattr(r.probe, "name", "") or "")
        if name in excluded:
            left_out += 1
            continue
        if not getattr(r.result, "ok", True):
            failed += 1
            continue
        items = [json.dumps(e, default=str, ensure_ascii=False)
                 for e in (getattr(r.result, "evidence", None) or [])]
        body = "\n".join([str(r.result.summary or "").strip(), *items]).strip()
        if not body or body in seen:
            repeated += bool(body)
            continue
        seen.add(body)
        head = f"### [{r.id}] {_call(name, dict(r.arguments or {}))}"
        groups.setdefault(name, []).append((head, f"{head}\n{body}"))
    blocks = [b for name in sorted(groups, key=lambda n: rank.get(n, len(rank))) for b in groups[name]]
    shown, omitted, total = [], [], 0
    for head, block in blocks:
        if omitted or total + len(block) > EVIDENCE_CHARS:
            omitted.append(head.removeprefix("### "))
            continue
        shown.append(block)
        total += len(block) + 2
    text = "\n\n".join(shown) if shown else "(nothing was retrieved)"
    if omitted:
        text += (f"\n\n({len(omitted)} more results are not shown here; each can be run again as written: "
                 + "; ".join(omitted) + ")")
    return text, {"results": len(shown), "omitted": len(omitted), "chars": len(text),
                  "left_out": left_out, "failed": failed, "repeated": repeated}
