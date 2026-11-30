"""The method's closing call and its ablation switches, on a run with no
benchmark and no model behind it."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from sheldon.core.types import Usage
from sheldon.methods.sheldon import candidate_analysis, stages
from sheldon.methods.sheldon.prompts import render
from sheldon.methods.sheldon.run import Asked, Run
from sheldon.methods.sheldon.schemas import ExploreOut, HypothesisDraft, RegionDraft, ReviseOut
from sheldon.methods.sheldon.state import SHELVED, State


class _Budget:
    def ok(self) -> bool:
        return True


class StubRun(Run):
    def __init__(self, params: dict[str, Any] | None = None, executable: bool = False):
        self.events: list[tuple[str, dict]] = []
        ctx = SimpleNamespace(
            trace=SimpleNamespace(log=lambda kind, **kw: self.events.append((kind, kw))),
            budget=_Budget(),
            tools=None,
        )
        p = dict(params or {})
        super().__init__(
            ctx=ctx, task=SimpleNamespace(id="t", question="q"), param=lambda k, d=None: p.get(k, d)
        )
        self._executable = executable

    def executable(self) -> str:
        return "contract" if self._executable else ""

    def scored(self) -> bool:
        return False

    def objective(self) -> str:
        return "evaluate"

    def workspace(self) -> str:
        return ""

    def score_of(self, r: Any) -> float | None:
        return r.score

    def situation(self) -> str:
        return "the task"

    def has_tools(self) -> bool:
        return True


def _tested(s: State, statement: str, round_i: int = 1) -> Any:
    h = s.add(statement, "why", "r", round_i)
    s.tested(h, round_i)
    return h


async def test_without_comparative_analysis_a_round_goes_from_candidate_analyses_to_exploit(
    monkeypatch,
):
    from sheldon.methods.sheldon import loop

    run = StubRun({"comparative_analysis": False})
    asked_for: list[str] = []

    async def fake_staged(_run, step, tools=None):
        asked_for.append(step.template)
        out = {
            "explore": ExploreOut(hypotheses=[HypothesisDraft(statement="a claim", region="r")]),
            "exploit": ReviseOut(),
        }.get(step.template)
        return Asked(out, Usage(), [])

    async def fake_analyses(_run, _hids):
        return Usage()

    monkeypatch.setattr(loop, "staged", fake_staged)
    monkeypatch.setattr(candidate_analysis, "run_all", fake_analyses)
    run.round = 1
    _usage, tested = await loop.round_staged(run)
    assert tested and asked_for == ["explore", "exploit"]
    assert ("comparative_analysis.skipped", {"round": 1}) in run.events


async def test_with_comparative_analysis_the_round_is_as_before(monkeypatch):
    from sheldon.methods.sheldon import loop

    run = StubRun()
    asked_for: list[str] = []

    async def fake_staged(_run, step, tools=None):
        asked_for.append(step.template)
        out = {
            "explore": ExploreOut(hypotheses=[HypothesisDraft(statement="a claim", region="r")]),
            "exploit": ReviseOut(),
        }.get(step.template)
        return Asked(out, Usage(), [])

    async def fake_analyses(_run, _hids):
        return Usage()

    monkeypatch.setattr(loop, "staged", fake_staged)
    monkeypatch.setattr(candidate_analysis, "run_all", fake_analyses)
    run.round = 1
    await loop.round_staged(run)
    assert asked_for == ["explore", "comparative_analysis", "exploit"]
    assert not [e for e in run.events if e[0] == "comparative_analysis.skipped"]


def test_session_exploit_says_where_its_observations_came_from():
    base = dict(
        tested=["h1"], executable="", observations="- [o1] x", hypotheses="", evidence="(none)"
    )
    assert (
        "filed as the observations below"
        in render("session_exploit", **base, after_comparative=True).user
    )
    assert (
        "the candidate analyses' results are below"
        in render("session_exploit", **base, after_comparative=False).user
    )


def _two_rounds(state: State) -> Any:
    h = _tested(state, "the claim", 1)
    h.notes = "round-1 notes"
    state.observe(
        "seen in round one", "r", [], 1, "local", [{"hypothesis": h.id, "relation": "supports"}]
    )
    return h


def test_round_memory_shows_only_this_rounds_observations_and_counts():
    s = State()
    s.add_region("o", "axis", "r", "a region", 1)
    h = _two_rounds(s)
    assert s.counts(h.id) == (1, 0) and "round-1 notes" in s.render_hypothesis(h)
    counted = s.render_regions("o")
    s.memory_round = 2
    assert s.visible() == [] and s.render_observations() == "(none yet)"
    assert s.counts(h.id) == (0, 0)
    text = s.render_hypothesis(h)
    assert "supporting" not in text and "round-1 notes" not in text
    assert "no observation supports or refutes it yet" in s.render_evidence([h.id])
    uncounted = s.render_regions("o")
    assert (
        "`r`: a region" in uncounted and "[" in counted and "[" not in uncounted
    )  # regions kept, counts dropped
    assert "[" in s.render_regions("h") or s.render_regions("h") == "(no regions declared)"
    o = s.observe(
        "seen in round one", "r", [], 2, "local", [{"hypothesis": h.id, "relation": "refutes"}]
    )
    assert o.round == 2 and len(s.observations) == 2 and s.counts(h.id) == (0, 1)
    assert len(s.snapshot()["observations"]) == 2


def test_round_memory_is_off_by_default_and_refuses_an_unknown_setting():
    s = State()
    h = _two_rounds(s)
    run = StubRun()
    run.state = s
    run.begin_round(2)
    assert s.memory_round is None and s.counts(h.id) == (1, 0)
    with pytest.raises(ValueError, match="observation_memory"):
        StubRun({"observation_memory": "none"}).round_memory()


def test_round_memory_scopes_the_retrievals_and_the_shells_directory(tmp_path):
    from sheldon.core.probes import CallableProbe, ProbeResult, ProbeSet, Retrieval, ShellProbe

    async def _unused(**_kw: Any) -> ProbeResult:
        return ProbeResult(summary="")

    run = StubRun({"observation_memory": "round"})
    labs = CallableProbe("get_lab_results", "labs", _unused)
    shell = ShellProbe(record_dir=tmp_path / "retrievals" / "t")
    run.ctx.tools = ProbeSet([labs, shell])
    run.ctx.tools.record_dir = tmp_path / "retrievals" / "t"
    run.ctx.tools.record.append(Retrieval("r1", labs, {}, ProbeResult(summary="round one")))
    run.round = 2
    run.begin_round(2)
    mirror = tmp_path / "retrievals_by_round" / "t" / "round2"
    assert shell.record_dir == str(mirror) and shell.env["SHELDON_RETRIEVALS"] == str(mirror)
    assert str(mirror) in shell.description
    assert run.visible_record() == []
    entry = Retrieval("r2", labs, {}, ProbeResult(summary="round two"))
    run.ctx.tools.record.append(entry)
    run.ctx.tools.view()._write(entry)  # a stage's view writes to both directories
    assert (mirror / "r2.json").exists() and (tmp_path / "retrievals" / "t" / "r2.json").exists()
    assert not (mirror / "r1.json").exists()
    assert [r.id for r in run.visible_record()] == ["r2"]
    assert (
        "memory.round",
        {"round": 2, "record_from": 1, "retrievals_dir": str(mirror)},
    ) in run.events


def _evidence_run(params: dict[str, Any]) -> StubRun:
    from sheldon.core.probes import CallableProbe, ProbeResult, ProbeSet, Retrieval

    async def _unused(**_kw: Any) -> ProbeResult:
        return ProbeResult(summary="")

    run = StubRun({"probes": ["run_shell"], **params})
    run.task = SimpleNamespace(id="t", question="The question.")
    run.ctx.benchmark = SimpleNamespace(answer_format="The format.")
    menu, labs = (
        CallableProbe(n, n, _unused) for n in ("get_available_data_menu", "get_lab_results")
    )
    run.ctx.tools = ProbeSet([menu, labs])
    panel = "All Lab Results:\n" + "\n".join(f"Test {i}: {i} mg/dL" for i in range(4))
    run.ctx.tools.record.extend(
        [
            Retrieval("r1", labs, {}, ProbeResult(summary=panel)),
            Retrieval("r2", menu, {}, ProbeResult(summary="Labs (4): Test 0 ... Test 3")),
            Retrieval("r3", labs, {"test_name": "x"}, ProbeResult(summary="one value")),
            Retrieval("r4", labs, {}, ProbeResult(summary=panel)),
        ]
    )
    broad = _tested(run.state, "A broad claim", 1)
    for i in range(3):
        run.state.observe(
            f"finding {i}",
            "r",
            ["r1"],
            1,
            "global",
            [{"hypothesis": broad.id, "relation": "supports"}],
        )
    return run


def _final(run: StubRun) -> str:
    step = stages.final_step(run)
    return render(step.template, **{**step.context, "tools": True}).user


@pytest.mark.parametrize("how", ["evidence", "ranked"])
def test_finalize_under_round_memory_sees_only_the_last_round(how):
    run = _evidence_run({"observation_memory": "round", "finalize": how})
    everything = _final(_evidence_run({"finalize": how}))
    assert "finding 0" in everything and "one value" in everything
    run.round = 2
    run.round_start[2] = 3  # r1..r3 retrieved in round 1
    run.state.memory_round = 2
    text = _final(run)
    assert "one value" not in text and "Labs (4)" not in text  # r2, r3: round 1 only
    assert "Test 3: 3 mg/dL" in text  # the panel, as round 2 retrieved it again (r4)
    assert "finding 0" not in text  # round-1 observations


def test_explore_can_be_limited_to_opening_the_working_set():
    run = StubRun({"explore_new": "first_round"})
    run.round = 1
    assert stages.explore_proposes(run)
    first = render("explore", **{**stages.explore_step(run).context, "tools": True})
    assert "Propose 5 hypotheses" in first.system
    stages.apply_explore(
        run, ExploreOut(hypotheses=[HypothesisDraft(statement="opening claim", region="r")]), []
    )
    old = next(iter(run.state.hypotheses.values()))
    run.state.shelve(old, "set aside", 1)
    run.round = 2
    assert not stages.explore_proposes(run)
    later = render("explore", **{**stages.explore_step(run).context, "tools": True})
    assert "do not propose hypotheses" in later.system and "Propose 3" not in later.system
    assert "combination" not in later.system
    done = stages.apply_explore(
        run,
        ExploreOut(
            hypotheses=[HypothesisDraft(statement="a new claim", region="r")],
            revive=[old.id],
            hypothesis_regions=[RegionDraft(axis="a", name="new region", description="d")],
        ),
        [],
    )
    assert done["added"] == [] and done["revived"] == [] and done["dropped_not_proposing"] == 2
    assert len(run.state.hypotheses) == 1 and old.status == SHELVED
    assert "new region" in run.state.h_regions  # the map still grows


def test_explore_proposes_every_round_by_default_and_refuses_an_unknown_setting():
    run = StubRun()
    run.round = 3
    assert stages.explore_proposes(run)
    later = stages.explore_step(run).context
    assert later["propose"] is True
    with pytest.raises(ValueError, match="explore_new"):
        stages.explore_proposes(StubRun({"explore_new": "never"}))


def test_at_their_defaults_the_switches_leave_the_prompts_as_they_were():
    run = StubRun()
    _tested(run.state, "a claim", 1)
    for round_i, n in ((1, 5), (2, 3)):
        run.round = round_i
        out = render("explore", **{**stages.explore_step(run).context, "tools": True})
        assert (
            f"Propose {n} hypotheses" in out.system
            and "and propose hypotheses to test" in out.system
        )
        assert "do not propose hypotheses" not in out.system
    assert stages.comparative_analysis_enabled(run) and not run.round_memory()


# -- the closing call ---------------------------------------------------------


def test_ranked_is_the_default_and_an_unknown_finalize_is_refused():
    run = _evidence_run({})
    assert stages.final_step(run).template == "finalize"
    text = _final(run)
    assert "**Hypotheses, best first**" in text and "3 supporting, 0 refuting" in text
    with pytest.raises(ValueError, match="unknown finalize"):
        stages.final_step(_evidence_run({"finalize": "best"}))


def test_the_evidence_finalize_puts_the_task_first_and_shows_nothing_ranked():
    run = _evidence_run({"finalize": "evidence"})
    step = stages.final_step(run)
    assert step.template == "finalize_evidence" and step.required
    text = _final(run)
    task = "The question.\n\nThe format."
    assert task in text
    assert (
        text.index(task)
        < text.index("## Hypotheses considered")
        < text.index("## Observations made")
        < text.index("## Evidence retrieved")
    )
    assert "- A broad claim" in text
    for ranked in ("best first", "supporting", "refuting", "(tested"):
        assert ranked not in text
    # the observations, content only, in the order filed
    assert [text.index(f"- finding {i}") for i in range(3)] == sorted(
        text.index(f"- finding {i}") for i in range(3)
    )
    assert "supports" not in text
    # every distinct result of the task's own tools, whole and once, in the tools' order
    assert text.count("Test 3: 3 mg/dL") == 1 and "one value" in text
    assert text.index("Labs (4)") < text.index("All Lab Results")
    stats = next(kw for kind, kw in run.events if kind == "finalize.context")
    assert stats["how"] == "evidence" and stats["results"] == 3 and stats["repeated"] == 1


def test_the_evidence_finalize_leaves_out_generic_tools_and_failed_calls():
    from sheldon.core.probes import CallableProbe, ProbeResult, Retrieval

    async def _unused(**_kw: Any) -> ProbeResult:
        return ProbeResult(summary="")

    run = _evidence_run({"finalize": "evidence"})
    shell = CallableProbe("run_shell", "shell", _unused)
    labs = run.ctx.tools.probes["get_lab_results"]
    run.ctx.tools.record.extend(
        [
            Retrieval("r5", shell, {"command": "ls"}, ProbeResult(summary="r1.json r2.json")),
            Retrieval(
                "r6", labs, {"test_name": "y"}, ProbeResult(summary="lookup failed", ok=False)
            ),
        ]
    )
    text = _final(run)
    assert "r1.json" not in text and "lookup failed" not in text
    stats = next(kw for kind, kw in run.events if kind == "finalize.context")
    assert stats["left_out"] == 1 and stats["failed"] == 1


def test_evidence_past_the_cap_is_named_not_cut(monkeypatch):
    monkeypatch.setattr(stages, "EVIDENCE_CHARS", 90)
    text = _final(_evidence_run({"finalize": "evidence"}))
    assert "Labs (4)" in text and "Test 3: 3 mg/dL" not in text
    assert "more results are not shown here" in text and "[r1] get_lab_results()" in text


# -- the observation-space switches -------------------------------------------
#
#   observations: shared | attached       one list every stage reads, or evidence on hypotheses
#   explore_looks: true | false           explore with tools, or from the state alone
#   observation_regions: true | false     a map of kinds of evidence, or none


def _attached_state(n: int = 3) -> State:
    s = State()
    s.attached = True
    for i in range(n):
        _tested(s, f"claim number {i}", 1)
    return s


def test_the_switches_default_to_the_full_method_and_refuse_unknown_values():
    run = StubRun()
    stages.configure_observations(run)
    assert run.state.attached is False and run.state.o_space is True
    assert not [e for e in run.events if e[0] == "ablation"]
    assert stages.explore_looks(run) and stages.spaces(run) == ("h", "o")
    for params, match in (
        ({"observations": "per_hypothesis"}, "observations"),
        ({"observation_regions": "false"}, "observation_regions"),
        ({"explore_looks": 0}, "explore_looks"),
    ):
        with pytest.raises(ValueError, match=match):
            stages.configure_observations(StubRun(params))


def test_attached_files_a_finding_on_three_hypotheses_three_times():
    s = _attached_state()
    verdicts = [
        {"hypothesis": "h1", "relation": "supports", "why": "a"},
        {"hypothesis": "h2", "relation": "refutes", "why": "b"},
        {"hypothesis": "h3", "relation": "neutral", "why": "c"},
    ]
    found, extra = s.observe_all("latency rose at 13:05", "r", ["r1"], 1, "global_test", verdicts)
    assert len(found) == 3 and extra == 2
    assert [list(o.verdicts) for o in found] == [["h1"], ["h2"], ["h3"]]
    assert s.counts("h2") == (0, 1)


def test_attached_shows_evidence_only_under_its_hypothesis():
    from sheldon.methods.sheldon.state import ATTACHED_NOTE

    s = _attached_state(2)
    s.observe_all(
        "x happened", "r", ["r1"], 1, "local", [{"hypothesis": "h1", "relation": "supports"}]
    )
    assert s.render_observations() == ATTACHED_NOTE == s.render_evidence(["h1"])
    shown = s.render_hypothesis(s.hypotheses["h1"])
    assert "  - x happened  [sources r1]" in shown
    assert "o1" not in shown and "region" not in shown.split("\n", 1)[1]  # no id, no region
    for verdict in ("supports", "supporting", "refut", "neutral"):  # no evidence map
        assert verdict not in shown
    assert "[o1]" not in s.render_hypothesis(s.hypotheses["h2"])


def test_attached_gives_a_finding_without_a_verdict_to_its_analysis_or_drops_it():
    s = _attached_state(1)
    found, _ = s.observe_all("a local note", "r", [], 1, "local", [], owner="h1")
    assert [o.verdicts["h1"]["relation"] for o in found] == ["neutral"]
    found, _ = s.observe_all("a global note", "r", [], 1, "global_test", [], owner="")
    assert found == []


def test_attached_folds_a_repeat_on_the_same_hypothesis_only():
    s = _attached_state(2)
    a, _ = s.observe_all(
        "same", "r", ["r1"], 1, "local", [{"hypothesis": "h1", "relation": "supports"}]
    )
    b, _ = s.observe_all(
        "same", "r", ["r2"], 2, "local", [{"hypothesis": "h1", "relation": "supports"}]
    )
    c, _ = s.observe_all(
        "same", "r", ["r3"], 2, "local", [{"hypothesis": "h2", "relation": "refutes"}]
    )
    assert a[0].id == b[0].id and a[0].sources == ["r1", "r2"] and c[0].id != a[0].id


def test_shared_files_one_observation_as_before():
    s = State()
    _tested(s, "one", 1)
    _tested(s, "two", 1)
    found, extra = s.observe_all(
        "x",
        "r",
        [],
        1,
        "global_test",
        [{"hypothesis": "h1", "relation": "supports"}, {"hypothesis": "h2", "relation": "refutes"}],
    )
    assert len(found) == 1 and extra == 0 and set(found[0].verdicts) == {"h1", "h2"}


@pytest.mark.parametrize("how", ["evidence", "ranked"])
def test_attached_closing_call_sees_only_the_hypotheses_and_their_evidence(how):
    run = _evidence_run({"finalize": how})
    run.state.attached = True
    text = _final(run)
    assert "finding 0" in text  # on the hypothesis it judged
    assert "one value" not in text and "All Lab Results" not in text  # no retrievals
    assert "supporting" not in text and "supports" not in text  # no evidence map
    if how == "evidence":
        assert (
            "## Hypotheses and the evidence on each" in text and "## Evidence retrieved" not in text
        )
        assert "- A broad claim\n  - finding 0" in text and "supports" not in text
        stats = next(kw for kind, kw in run.events if kind == "finalize.context")
        assert stats["how"] == "evidence-attached"


def test_explore_without_tools_is_offered_none_and_not_told_to_look():
    run = StubRun({"explore_looks": False})
    run.round = 1
    step = stages.explore_step(run)
    assert step.tools is False and step.steps == 0 and step.context["tools"] is False
    out = render("explore", **step.context)
    assert "use the tools to look" not in out.system
    default = render("explore", **{**stages.explore_step(StubRun()).context, "tools": True})
    assert "use the tools to look" in default.system


def test_explore_without_the_look_line_keeps_its_tools():
    # `explore_look_instruction: false` drops only the line telling explore to
    # look before it proposes; the tools and their step allowance stay, and
    # nothing else in the prompt changes.
    for first in (True, False):
        run, base = StubRun({"explore_look_instruction": False}), StubRun()
        for r in (run, base):
            stages.configure_observations(r)
            r.round = 1 if first else 2
        step, ref = stages.explore_step(run), stages.explore_step(base)
        assert step.tools == ref.tools and step.steps == ref.steps > 0
        out = render("explore", **{**step.context, "tools": True})
        default = render("explore", **{**ref.context, "tools": True})
        assert "use the tools to look" not in out.system and "use the tools to look" in default.system
        dropped = [line for line in default.system.splitlines() if line not in out.system.splitlines()]
        assert len(dropped) == 1 and dropped[0].startswith("- You can use the tools to look")
        assert out.user == default.user
    with pytest.raises(ValueError, match="explore_look_instruction"):
        stages.configure_observations(StubRun({"explore_look_instruction": "no"}))


def test_without_observation_regions_no_stage_is_shown_a_map_of_evidence():
    run = StubRun({"observation_regions": False})
    stages.configure_observations(run)
    assert stages.spaces(run) == ("h",)
    _tested(run.state, "a claim", 1)
    run.round = 2
    texts = []
    for step in (stages.explore_step(run), stages.comparative_analysis_step(run)):
        assert "observation_regions" not in json.dumps(step.tool) and '"region"' not in json.dumps(
            step.tool["input_schema"].get("$defs", {}).get("ObservationDraftNoRegion", {})
        )
        p = render(step.template, **{**step.context, "tools": True})
        texts.append(p.system + p.user)
    p = render("merge_regions", **{**stages.merge_step(run, ["h"]).context, "tools": True})
    texts.append(p.system + p.user)
    for t in texts:
        assert "bservation region" not in t and "and evidence could lie" not in t
    o = run.state.observe(
        "x", "logs", ["r1"], 2, "local", [{"hypothesis": "h1", "relation": "supports"}]
    )
    assert o.region == "" and "region" not in run.state.render_observation(o)
    assert not run.state.o_regions
    assert (
        "ablation",
        {"observations": "shared", "observation_regions": False, "hypothesis_regions": True, "explore_looks": True,
         "explore_look_instruction": True},
    ) in run.events


@pytest.mark.parametrize("how", ["ranked", "evidence"])
def test_the_closing_call_can_leave_the_retrievals_out(how):
    full = _final(_evidence_run({"finalize": how}))
    assert "one value" in full and "All Lab Results" in full
    run = _evidence_run({"finalize": how, "finalize_retrievals": False})
    text = _final(run)
    assert "one value" not in text and "All Lab Results" not in text and "Labs (4)" not in text
    assert "finding 0" in text  # the observations stay
    assert "- A broad claim" in text or "[h1] A broad claim" in text  # so do the hypotheses
    if how == "ranked":
        assert "**Retrievals**" not in text and "retrieval ids and their contents" not in text
    else:
        assert "## Evidence retrieved" not in text and "evidence it retrieved" not in text
        assert "and the observations it made." in text
    with pytest.raises(ValueError, match="finalize_retrievals"):
        stages.final_step(_evidence_run({"finalize": how, "finalize_retrievals": "no"}))


def test_the_ranked_closing_call_can_be_asked_for_code():
    run = _evidence_run({"finalize": "ranked", "finalize_program": True})
    run._executable = True
    step = stages.final_step(run)
    system = render(step.template, **{**step.context, "tools": True}).system
    assert "Answer with code, not a grid typed out by hand" in system
    run = _evidence_run({"finalize": "ranked"})
    run._executable = True
    step = stages.final_step(run)
    assert "Answer with code" not in render(step.template, **{**step.context, "tools": True}).system


def test_attached_ranks_by_score_alone():
    s = State()
    weak, strong = _tested(s, "weak", 1), _tested(s, "strong", 1)
    for i in range(3):
        s.observe(
            f"for strong {i}",
            "r",
            [],
            1,
            "local",
            [{"hypothesis": strong.id, "relation": "supports"}],
        )
    assert [h.id for h in s.ranked()] == [strong.id, weak.id]  # shared: the evidence breaks the tie
    s.attached = True
    assert [h.id for h in s.ranked()] == [
        weak.id,
        strong.id,
    ]  # attached: no evidence map, order as proposed


def test_attached_exploit_is_not_asked_to_cite_observation_ids():
    run = StubRun()
    run.state = _attached_state(1)
    run.round = 1
    text = render("exploit", **{**stages.exploit_step(run).context, "tools": True}).system
    assert "observation ids" not in text and "Weigh the evidence listed under each claim" in text
    default = StubRun()
    _tested(default.state, "a claim", 1)
    text = render("exploit", **{**stages.exploit_step(default).context, "tools": True}).system
    assert "cite those observation ids" in text


def test_resume_round_cuts_the_state_back_to_a_round(tmp_path):
    import json

    from sheldon.methods.sheldon.resume import at_round
    from sheldon.runner import _safe

    s = State()
    a = _tested(s, "early claim", 1)
    b = s.add("late claim", "", "r", 3)
    s.tested(b, 3)
    s.observe(
        "seen in round 1", "r", ["r1"], 1, "local", [{"hypothesis": a.id, "relation": "supports"}]
    )
    s.observe(
        "seen in round 3", "r", ["r9"], 3, "local", [{"hypothesis": b.id, "relation": "supports"}]
    )
    tid = "task one"
    (tmp_path / "traces").mkdir()
    events = [
        {"t": 1, "kind": "tool"},
        {"t": 2, "kind": "tool"},
        {"t": 5, "kind": "round.done", "round": 1, "tested": [a.id], "shelved": []},
        {"t": 7, "kind": "tool"},
        {"t": 9, "kind": "round.done", "round": 3, "tested": [a.id, b.id], "shelved": []},
    ]
    (tmp_path / "traces" / f"{_safe(tid)}.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events)
    )
    cut, retrieved = at_round(tmp_path, tid, s.snapshot(), 1)
    assert list(cut.hypotheses) == [a.id] and cut.hypotheses[a.id].status == "tested"
    assert [o.content for o in cut.observations.values()] == ["seen in round 1"]
    assert retrieved == 2
    assert at_round(tmp_path, tid, s.snapshot(), 2) is None  # round 2 was never closed


# -- candidate_analysis_batch ---------------------------------------------------


def _batch_out(observations, results):
    from sheldon.methods.sheldon.schemas import (
        LocalBatchOut,
        LocalResult,
        ObservationDraft,
        VerdictDraft,
    )

    return LocalBatchOut(
        observations=[
            ObservationDraft(content=c, region="r", sources=["r1"],
                             verdicts=[VerdictDraft(hypothesis=h, relation=rel) for h, rel in vs])
            for c, vs in observations
        ],
        results=[LocalResult(**r) for r in results],
    )


async def test_a_batch_tests_the_round_in_one_call_and_leaves_an_unjudged_claim_untested(monkeypatch):
    run = StubRun({"candidate_analysis_batch": True})
    run.round = 1
    a = run.state.add("claim a", "why", "r", 1)
    b = run.state.add("claim b", "why", "r", 1)
    steps = []

    async def fake_staged(_run, step, tools=None):
        steps.append(step)
        out = _batch_out([("bears on a", [(a.id, "supports")])],
                         [{"hypothesis": a.id, "notes": "checked a", "done": True},
                          {"hypothesis": b.id, "notes": "looked at b", "done": True}])
        return Asked(out, Usage(), [])

    monkeypatch.setattr(candidate_analysis, "staged", fake_staged)
    await candidate_analysis.run_all(run, [a.id, b.id])
    assert len(steps) == 1 and steps[0].template == "candidate_analysis_batch"
    assert [h["id"] for h in steps[0].context["hypotheses"]] == [a.id, b.id]
    assert steps[0].steps == 12 * 2  # the per-claim step allowance, for both claims
    assert a.status == "tested" and a.notes == "checked a"
    # b was reported on but nothing filed judges it: not tested, loop ended
    assert b.status == "pending"
    assert ("candidate_analysis.unjudged", {"round": 1, "hypothesis": b.id, "iteration": 1,
                                            "reported": True}) in run.events
    done = {kw["hypothesis"]: kw["stop"] for k, kw in run.events if k == "candidate_analysis.done"}
    assert done == {a.id: "done", b.id: "unjudged"}


async def test_a_shared_observation_lands_on_every_claim_it_judges(monkeypatch):
    run = StubRun({"candidate_analysis_batch": True})
    run.round = 1
    a = run.state.add("claim a", "why", "r", 1)
    b = run.state.add("claim b", "why", "r", 1)

    async def fake_staged(_run, step, tools=None):
        return Asked(_batch_out([("one check, two claims", [(a.id, "supports"), (b.id, "refutes")])],
                                [{"hypothesis": a.id, "done": True}, {"hypothesis": b.id, "done": True}]),
                     Usage(), [])

    monkeypatch.setattr(candidate_analysis, "staged", fake_staged)
    await candidate_analysis.run_all(run, [a.id, b.id])
    assert len(run.state.observations) == 1
    assert run.state.counts(a.id) == (1, 0) and run.state.counts(b.id) == (0, 1)
    assert a.status == b.status == "tested"


async def test_a_batch_revision_is_a_sibling_of_its_own_claim_and_only_it_goes_on(monkeypatch):
    run = StubRun({"candidate_analysis_batch": True, "candidate_analysis_max_evals": 2})
    run.round = 1
    a = run.state.add("claim a", "why", "r", 1)
    b = run.state.add("claim b", "why", "r", 1)
    seen = []

    async def fake_staged(_run, step, tools=None):
        ids = [h["id"] for h in step.context["hypotheses"]]
        seen.append(ids)
        if len(seen) == 1:
            out = _batch_out([("a holds", [(a.id, "supports")]), ("b is off", [(b.id, "refutes")])],
                             [{"hypothesis": a.id, "done": True},
                              {"hypothesis": b.id, "statement": "claim b, narrowed", "revision_basis": "evidence",
                               "rationale": "the check showed it", "predicts_improvement": True}])
        else:
            out = _batch_out([("narrowed b holds", [(ids[0], "supports")])],
                             [{"hypothesis": ids[0], "done": True}])
        return Asked(out, Usage(), [])

    monkeypatch.setattr(candidate_analysis, "staged", fake_staged)
    await candidate_analysis.run_all(run, [a.id, b.id])
    child = next(h for h in run.state.hypotheses.values() if h.parent == b.id)
    assert seen == [[a.id, b.id], [child.id]]  # a was done; only b's line went on, as its revision
    assert child.statement == "claim b, narrowed" and child.status == "tested"
    assert run.state.counts(child.id) == (1, 0)


async def test_one_claim_takes_the_per_claim_path_even_when_batching(monkeypatch):
    run = StubRun({"candidate_analysis_batch": True})
    run.round = 1
    a = run.state.add("claim a", "why", "r", 1)
    called = []

    async def fake_one(_run, h):
        called.append(h.id)
        return Usage()

    monkeypatch.setattr(candidate_analysis, "one", fake_one)
    await candidate_analysis.run_all(run, [a.id])
    assert called == [a.id]


def test_batching_is_refused_where_candidates_are_scored():
    class Scored(StubRun):
        def scored(self) -> bool:
            return True

    with pytest.raises(ValueError, match="unscored"):
        candidate_analysis.batched(Scored({"candidate_analysis_batch": True}))
    assert candidate_analysis.batched(Scored()) is False


def test_resume_reads_a_claims_notes_out_of_a_batch_log(tmp_path):
    from sheldon.methods.sheldon.resume import _last_notes
    from sheldon.runner import _safe

    tid = "task one"
    d = tmp_path / "traces"
    d.mkdir()
    (d / f"{_safe(tid)}.codex.r1.candidate_analysis.h1.1.log").write_text(
        'x\n{"notes": "h1 alone, round 1"}\n')
    (d / f"{_safe(tid)}.codex.r2.candidate_analysis.batch.1.log").write_text(
        'x\n' + json.dumps({"results": [{"hypothesis": "h1", "notes": "h1 in the batch"},
                                        {"hypothesis": "h2", "notes": "h2 in the batch"}],
                            "observations": []}) + "\n")
    assert _last_notes(tmp_path, tid, "h1", 1) == "h1 alone, round 1"
    assert _last_notes(tmp_path, tid, "h1", 2) == "h1 in the batch"
    assert _last_notes(tmp_path, tid, "h2", 2) == "h2 in the batch"
    assert _last_notes(tmp_path, tid, "h3", 2) == ""  # in no call


# -- round_in_codex ------------------------------------------------------------


def test_a_round_in_codex_needs_batching_and_codex():
    from sheldon.methods.sheldon import codex_round

    with pytest.raises(ValueError, match="round_in_codex"):
        codex_round.enabled(StubRun({"round_in_codex": True}))
    with pytest.raises(ValueError, match="round_in_codex"):
        codex_round.enabled(StubRun({"round_in_codex": True, "candidate_analysis_batch": True}))
    assert codex_round.enabled(StubRun({"round_in_codex": True, "candidate_analysis_batch": True,
                                        "candidate_analysis_engine": "codex"}))
    assert not codex_round.enabled(StubRun())


async def test_a_round_in_codex_keeps_one_session_from_local_tests_to_exploit(monkeypatch):
    from sheldon.methods.sheldon import codex_round
    from sheldon.methods.sheldon.schemas import EvidenceOut, ReviseOp

    run = StubRun({"round_in_codex": True, "candidate_analysis_batch": True,
                   "candidate_analysis_engine": "codex"})
    run.ctx.scratch = {}
    run.round = 2
    h = _tested(run.state, "the claim", 2)
    seen = []

    async def fake_run_all(_run, hids):
        seen.append(("local", run.ctx.scratch.get("codex_session"), tuple(hids)))
        return Usage()

    async def fake_staged(_run, step, tools=None):
        seen.append((step.tag, run.ctx.scratch.get("codex_session"), step.context.get("in_session")))
        out = (EvidenceOut(summary="weighed") if step.template == "comparative_analysis"
               else ReviseOut(ops=[ReviseOp(hypothesis=h.id, op="keep", rationale="holds")]))
        return Asked(out, Usage(), [])

    monkeypatch.setattr(candidate_analysis, "run_all", fake_run_all)
    monkeypatch.setattr(codex_round, "staged", fake_staged)
    await codex_round.run_round(run, [h.id])
    assert seen == [("local", "r2", (h.id,)),
                    ("candidate_analysis.comparative", "r2", True),
                    ("candidate_analysis.exploit", "r2", True)]
    assert "codex_session" not in run.ctx.scratch  # closed with the round
    assert ("exploit.done", {"round": 2, "keep": [h.id], "repair": [], "refine": [], "shelve": []}) in run.events


def test_the_in_session_line_is_only_in_a_codex_round():
    base = dict(situation="s", hypotheses="h", observations="o", o_regions="r", evidence="e", tools=True,
                executable="")
    for name in ("comparative_analysis", "exploit"):
        plain, inside = render(name, **base), render(name, **base, in_session=True)
        assert "This continues the conversation" not in plain.user
        assert inside.user.startswith("This continues the conversation") and plain.system == inside.system


async def _whole_rounds(monkeypatch, params, rounds):
    """Drive `run_whole_round` for `rounds` rounds against a stand-in staged
    that plays the codex engine's session registry; returns what each call saw."""
    from sheldon.methods.sheldon import codex_round
    from sheldon.methods.sheldon.schemas import EvidenceOut, SelectOut

    run = StubRun({"round_in_codex": "all", "candidate_analysis_batch": True,
                   "candidate_analysis_engine": "codex", "select_k": 1, **params})
    run.ctx.scratch = {}
    seen = []

    async def fake_staged(_run, step, tools=None):
        key = run.ctx.scratch.get("codex_session")
        seen.append((run.round, step.tag, key, step.context.get("in_session")))
        run.ctx.scratch.setdefault("codex_sessions", {}).setdefault(key, {"id": key})
        out = {"explore": ExploreOut(hypotheses=[HypothesisDraft(statement=f"claim {run.round}{x}", region="r")
                                                 for x in "ab"]),
               "select": SelectOut(chosen=[h.id for h in run.state.of("pending")][:1]),
               "comparative_analysis": EvidenceOut(), "exploit": ReviseOut()}[step.template]
        return Asked(out, Usage(), [])

    async def fake_run_all(_run, hids):
        seen.append((run.round, "local", run.ctx.scratch.get("codex_session"), None))
        for hid in hids:
            run.state.tested(run.state.hypotheses[hid], run.round)
        return Usage()

    monkeypatch.setattr(codex_round, "staged", fake_staged)
    monkeypatch.setattr(candidate_analysis, "run_all", fake_run_all)
    for r in range(1, rounds + 1):
        run.round = r
        _, tested = await codex_round.run_whole_round(run)
        assert tested and "codex_session" not in run.ctx.scratch
    return seen


async def test_a_whole_round_in_codex_runs_every_stage_in_one_session(monkeypatch):
    seen = await _whole_rounds(monkeypatch, {}, 2)
    assert [(r, tag) for r, tag, _k, _s in seen] == [
        (1, "candidate_analysis.explore"), (1, "local"),
        (1, "candidate_analysis.comparative"), (1, "candidate_analysis.exploit"),
        (2, "candidate_analysis.explore"), (2, "candidate_analysis.select"), (2, "local"),
        (2, "candidate_analysis.comparative"), (2, "candidate_analysis.exploit")]
    assert {k for r, _t, k, _s in seen if r == 1} == {"r1"} and {k for r, _t, k, _s in seen if r == 2} == {"r2"}
    # each round's opening call starts a session; everything after it continues one
    assert [s for _r, t, _k, s in seen if t == "candidate_analysis.explore"] == [False, False]
    assert [s for _r, t, _k, s in seen if t == "candidate_analysis.select"] == [True]


async def test_a_task_scoped_session_carries_across_rounds(monkeypatch):
    seen = await _whole_rounds(monkeypatch, {"codex_session_scope": "task"}, 2)
    assert {k for _r, _t, k, _s in seen} == {"task"}
    assert [s for _r, t, _k, s in seen if t == "candidate_analysis.explore"] == [False, True]


def test_a_whole_round_in_codex_is_refused_where_it_cannot_run():
    from sheldon.methods.sheldon import codex_round

    ok = {"candidate_analysis_batch": True, "candidate_analysis_engine": "codex"}
    assert codex_round.mode(StubRun({"round_in_codex": True, **ok})) == "analysis"
    assert codex_round.whole_round(StubRun({"round_in_codex": "all", **ok}))
    with pytest.raises(ValueError, match="explore without tools"):
        codex_round.mode(StubRun({"round_in_codex": "all", "explore_looks": False, **ok}))
    with pytest.raises(ValueError, match="round_in_codex must be"):
        codex_round.mode(StubRun({"round_in_codex": "everything", **ok}))
    with pytest.raises(ValueError, match="codex_session_scope"):
        codex_round.mode(StubRun({"round_in_codex": "all", "codex_session_scope": "run", **ok}))


async def test_without_a_plan_the_codex_round_opens_on_the_original_question(monkeypatch):
    from sheldon.methods.sheldon import codex_round

    seen = {}

    async def fake_staged(run, step, tools=None):
        seen.setdefault(step.template, step)
        return Asked(None, Usage(), [])

    monkeypatch.setattr(codex_round, "staged", fake_staged)
    base = {"round_in_codex": "all", "candidate_analysis_batch": True, "candidate_analysis_engine": "codex"}
    for plan, first in ((False, True), (True, False)):
        seen.clear()
        run = StubRun({**base, "plan": plan})
        run.ctx.scratch = {}
        run.round = 1
        await codex_round.run_whole_round(run)
        step = seen["explore"]
        assert bool(step.context.get("question_first")) is first
        prompt = render(step.template, **{**step.context, "tools": True})
        text = f"{prompt.system}\n\n{prompt.user}"
        assert text.startswith("# Original task") is first
        assert ("<original_task>\nthe task\n</original_task>" in text) is first
        assert ("Do not generate the task's final answer" in text) is first
        assert text.splitlines().count("the task") == 1  # the statement once, wherever it sits
        # the session that explores tests next, with or without the plan
        assert "You test them in the next steps" in text and "Others build and test them" not in text


def test_explore_ends_on_its_three_sources_from_round_two_when_asked():
    def text(params, round_i):
        run = StubRun(params)
        _tested(run.state, "a claim", 1)
        run.round = round_i
        step = stages.explore_step(run)
        return render("explore", **{**step.context, "tools": True})

    on = {"explore_sources": True, "n_explore": 5}
    assert "where this round's hypotheses come from" not in text(on, 1).user  # round 1 has no state to draw on
    late = text(on, 2)
    assert late.user.rstrip().endswith("and for a new observation, which one.")
    for source in ("- New observations: look for observations we do not currently cover",
                   "- New or unexplored regions:", "- Combinations:"):
        assert source in late.user
    assert "Draw the 5 hypotheses from these three sources" in late.user
    # the closing section replaces the two lines it would contradict
    assert "drawn from the three sources in the last section" in late.system
    assert "least explored regions" not in late.system and "must be a combination" not in late.system
    off = text({}, 2)
    assert "three sources" not in off.user + off.system and "must be a combination" in off.system


# -- explore_observations, exploit_split ---------------------------------------


def test_explore_files_what_it_saw_as_provisional_observations():
    from sheldon.methods.sheldon.schemas import ExploreOutSeeing, SeenDraft

    run = StubRun({"explore_observations": True})
    run.round = 1
    step = stages.explore_step(run)
    assert step.schema is ExploreOutSeeing and step.context["seeing"] is True
    assert "## What you saw" in render("explore", **{**step.context, "tools": True}).system
    out = ExploreOutSeeing(
        hypotheses=[HypothesisDraft(statement="a claim", region="r")],
        observations=[SeenDraft(content="flag X evaluates on", region="flags", sources=["q1"]),
                      SeenDraft(content="  ", sources=[])],
    )
    result = stages.apply_explore(run, out, [])
    (o,) = run.state.observations.values()
    assert (o.origin, o.verdicts, o.sources) == ("explore", {}, ["q1"]) and result["seen"] == [o.id]
    assert run.state.provisional(o)
    assert "(provisional: seen while exploring, not tested)" in run.state.render_observation(o)
    # nothing counts it as support for the claim it was seen beside
    h = next(iter(run.state.hypotheses.values()))
    assert run.state.counts(h.id) == (0, 0)
    # a test that finds the same thing judges it, and it is provisional no longer
    run.state.observe("flag X evaluates on", "flags", ["r9"], 1, "local",
                      [{"hypothesis": h.id, "relation": "supports", "why": "seen"}])
    assert len(run.state.observations) == 1 and not run.state.provisional(o)
    assert "provisional" not in run.state.render_observation(o)


def test_explore_files_nothing_unless_asked():
    run = StubRun()
    run.round = 1
    step = stages.explore_step(run)
    assert step.schema is ExploreOut and step.context["seeing"] is False
    assert "What you saw" not in render("explore", **{**step.context, "tools": True}).system
    assert "seen" not in stages.apply_explore(run, ExploreOut(), [])
    # and not where explore has no tools to look with
    assert stages.explore_step(StubRun({"explore_observations": True, "explore_looks": False})).schema is ExploreOut


def test_a_split_sets_aside_the_refuted_part_and_keeps_the_rest_to_test():
    from sheldon.methods.sheldon.schemas import PartDraft, ReviseOpSplit, ReviseOutSplit

    run = StubRun({"exploit_split": True})
    run.round = 2
    h = _tested(run.state, "A was on and it amplified B", 2)
    step = stages.exploit_step(run)
    assert step.schema is ReviseOutSplit
    text = render("exploit", **{**step.context, "tools": True}).system
    assert "- `split`:" in text and "do not shelve it whole" in text
    out = ReviseOutSplit(ops=[ReviseOpSplit(hypothesis=h.id, op="split", rationale="o1, o2", parts=[
        PartDraft(statement="A was on", why="o1 shows it on"),
        PartDraft(statement="A amplified B", refuted=True, why="o2: B continued after A stopped"),
    ])])
    done = stages.apply_exploit(run, out)
    stands, refuted = [x for x in run.state.hypotheses.values() if x.parent == h.id]
    assert (stands.statement, stands.status) == ("A was on", "pending")
    assert refuted.status == "shelved" and "the evidence refutes" in refuted.reason and "o2" in refuted.reason
    assert h.status == "shelved" and h.reason == f"split into {stands.id}, {refuted.id}"
    assert done["split"] == [h.id]
    assert ("exploit.split", {"round": 2, "hypothesis": h.id, "parts": [stands.id, refuted.id],
                              "refuted": [refuted.id]}) in run.events


def test_a_split_into_fewer_than_two_parts_leaves_the_claim_as_it_was():
    from sheldon.methods.sheldon.schemas import PartDraft, ReviseOpSplit, ReviseOutSplit

    run = StubRun({"exploit_split": True})
    run.round = 2
    h = _tested(run.state, "one claim", 2)
    done = stages.apply_exploit(run, ReviseOutSplit(ops=[ReviseOpSplit(
        hypothesis=h.id, op="split", parts=[PartDraft(statement="only part")])]))
    assert done["keep"] == [h.id] and "split" not in done and h.status == "tested"
    assert len(run.state.hypotheses) == 1


def test_split_is_not_offered_unless_asked():
    run = StubRun()
    run.round = 1
    _tested(run.state, "a claim", 1)
    step = stages.exploit_step(run)
    assert step.schema is ReviseOut
    assert "split" not in render("exploit", **{**step.context, "tools": True}).system


# -- hypothesis_regions ----------------------------------------------------------


def test_without_hypothesis_regions_no_stage_is_shown_a_map_of_answers():
    run = StubRun({"hypothesis_regions": False})
    stages.configure_observations(run)
    assert stages.spaces(run) == ("o",)
    h = _tested(run.state, "a claim", 1)
    assert h.region == "" and not run.state.h_regions
    assert run.state.render_hypothesis(h).splitlines()[0] == f"- [{h.id}] a claim  (tested)"
    run.round = 2
    step = stages.explore_step(run)
    shape = json.dumps(step.tool["input_schema"])
    assert "hypothesis_regions" not in shape and "observation_regions" in shape
    assert "region" not in json.dumps(step.tool["input_schema"]["$defs"]["HypothesisDraftNoRegion"])
    p = render(step.template, **{**step.context, "tools": True})
    text = p.system + p.user
    assert "Hypothesis region" not in text and "a `region`" not in text and "least explored regions" not in text
    assert "You map where evidence could lie, and propose hypotheses to test." in text
    sel = stages.select_step(run)
    s = render(sel.template, **{**sel.context, "tools": True})
    assert "regions" not in s.system + s.user
    # a hypothesis explore proposes is filed with no region, whatever it names
    out = step.schema.model_validate({"hypotheses": [{"statement": "another claim", "rationale": "why"}]})
    stages.apply_explore(run, out, [])
    assert [x.region for x in run.state.hypotheses.values()] == ["", ""]


def test_with_neither_map_explore_has_no_map_section_and_nothing_is_merged():
    run = StubRun({"hypothesis_regions": False, "observation_regions": False, "max_regions": 1})
    stages.configure_observations(run)
    assert stages.spaces(run) == () and stages.merge_needed(run) == []
    run.round = 1
    step = stages.explore_step(run)
    assert set(step.schema.model_fields) == {"hypotheses", "revive"}
    p = render(step.template, **{**step.context, "tools": True})
    text = p.system + p.user
    assert "region" not in text and "axis" not in text and "The map" not in text
    assert "You open lines of investigation. You propose hypotheses to test." in text
    assert "## Before you propose" in text and "You can use the tools to look" in text  # explore still looks
    blind = render(step.template, **{**step.context, "tools": False})
    assert "Before you propose" not in blind.system  # nothing left to put under it


def test_the_three_sources_explore_needs_hypothesis_regions():
    with pytest.raises(ValueError, match="explore_sources"):
        stages.configure_observations(StubRun({"hypothesis_regions": False, "explore_sources": True}))
