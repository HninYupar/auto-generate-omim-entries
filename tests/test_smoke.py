"""The offline end-to-end run: the whole loop against the scripted model."""

from __future__ import annotations

import pytest

from sheldon import smoke


@pytest.mark.parametrize("mode", ["staged", "session"])
async def test_the_scripted_run_solves_its_three_tasks(mode):
    summary = await smoke.run(mode)
    assert summary["n"] == 3 and summary["score"] == 1.0 and not summary.get("errors")
    assert summary["merged"] == 3  # the full map was merged before round 2's explore, on every task


def _events(runs) -> list[dict]:
    import json

    return [
        json.loads(line)
        for t in runs.glob("*/traces/*.jsonl")
        for line in t.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.mark.parametrize("mode", ["staged", "session"])
@pytest.mark.parametrize(
    "params",
    [
        {"observations": "attached"},
        {"explore_looks": False},
        {"observation_regions": False},
        {"explore_looks": False, "observations": "attached", "observation_regions": False},
        {"hypothesis_regions": False, "observation_regions": False},
        {"hypothesis_regions": False, "observation_regions": False, "observations": "attached"},
        {"hypothesis_regions": False, "observation_regions": False, "candidate_analysis_batch": True},
        {"hypothesis_regions": False, "observation_regions": False, "observations": "attached",
         "candidate_analysis_batch": True},
        {"explore_looks": False, "hypothesis_regions": False, "observation_regions": False,
         "observations": "attached", "candidate_analysis_batch": True},
    ],
    ids=[
        "attached",
        "explore_without_tools",
        "no_observation_regions",
        "explore_without_tools_attached",
        "no_regions",
        "no_regions_attached",
        "no_regions_batched",
        "no_regions_attached_batched",
        "explore_without_tools_no_regions_attached_batched",
    ],
)
async def test_each_observation_switch_runs_the_scripted_tasks(mode, params):
    seen: list[dict] = []
    summary = await smoke.run(mode, params=params, inspect=lambda runs: seen.extend(_events(runs)))
    assert summary["n"] == 3 and summary["score"] == 1.0 and not summary.get("errors")
    assert len([e for e in seen if e.get("kind") == "ablation"]) == 3  # one per task
    final = [e for e in seen if e.get("kind") == "sheldon.final"]
    if params.get("observations") == "attached":
        assert all(len(o["verdicts"]) == 1 for f in final for o in f["observations"])
    if params.get("hypothesis_regions") is False:
        assert all(not f["h_regions"] for f in final)
        assert all(h["region"] == "" for f in final for h in f["hypotheses"])
    if params.get("observation_regions") is False:
        assert all(not f["o_regions"] for f in final)
        assert all(o["region"] == "" for f in final for o in f["observations"])
    explore = [e for e in seen if e.get("kind") == "llm" and "explore" in str(e.get("tag"))]
    offered = [set(e.get("tools_offered") or []) for e in explore]
    if params.get("explore_looks") is False:
        # every explore call was offered its submit tool at most
        assert explore and all(o <= {"submit_exploration"} for o in offered)
    else:
        assert any("run_python" in o for o in offered)  # the control's explore has the tools


@pytest.mark.parametrize("mode", ["staged", "session"])
async def test_a_batched_local_test_runs_the_scripted_tasks(mode):
    seen: list[dict] = []
    summary = await smoke.run(mode, params={"candidate_analysis_batch": True},
                              inspect=lambda runs: seen.extend(_events(runs)))
    assert summary["n"] == 3 and summary["score"] == 1.0 and not summary.get("errors")
    batches = [e for e in seen if e.get("kind") == "candidate_analysis.batch"]
    # round 1's two claims, one call per task; each got its own observation
    assert len(batches) == 3 and all(len(e["hypotheses"]) == 2 for e in batches)
    assert all(len(e["observations"]) == 2 for e in batches)
    assert not [e for e in seen if e.get("kind") == "candidate_analysis.unjudged"]


async def test_with_all_tools_every_session_turn_offers_the_same_tool_list():
    """`session_all_tools`: the tool list is part of the cached prefix, so a
    list that changes at each stage switch rewrites the whole conversation to
    the cache. Every turn that offers tools must offer the same ones."""
    seen: list[dict] = []
    summary = await smoke.run("session", params={"session_all_tools": True},
                              inspect=lambda runs: seen.extend(_events(runs)))
    assert summary["n"] == 3 and summary["score"] == 1.0 and not summary.get("errors")
    turns = [e for e in seen if e.get("kind") == "llm" and str(e.get("tag", "")).startswith("session.")]
    lists = {tuple(e.get("tools_offered") or []) for e in turns} - {()}
    assert len(lists) == 1
    assert {"submit_exploration", "submit_selection", "submit_evidence", "submit_revision"} <= set(next(iter(lists)))


@pytest.mark.parametrize("mode", ["staged", "session"])
async def test_explore_observations_and_split_run_the_scripted_tasks(mode):
    """Both switches widen an answer shape (explore's and exploit's); the
    scripted model answers in the old shapes, which the wider ones accept."""
    seen: list[dict] = []
    summary = await smoke.run(mode, params={"explore_observations": True, "exploit_split": True},
                              inspect=lambda runs: seen.extend(_events(runs)))
    assert summary["n"] == 3 and summary["score"] == 1.0 and not summary.get("errors")
    offered = [e for e in seen if e.get("kind") == "llm" and "explore" in str(e.get("tag"))]
    assert offered  # explore ran, with the wider tool on offer
