"""The closing stage's allowance: a task that spent its budget in the rounds
can still close with its tools, and nothing else about the budget moves."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from sheldon.core.budget import Budget
from sheldon.core.types import Usage
from sheldon.methods import stage
from sheldon.methods.stage import Prompt, ask


class Out(BaseModel):
    answer: str = ""


def test_the_cap_is_raised_only_by_what_is_missing():
    b = Budget(max_usd=5.0, max_calls=None)
    b.charge(Usage(cost_usd=4.2))
    assert b.ensure_usd(0.5) == 0.0 and b.max_usd == 5.0  # 0.8 left is enough
    b.charge(Usage(cost_usd=0.7))
    assert b.ensure_usd(0.5) == pytest.approx(0.4) and b.max_usd == pytest.approx(5.4)
    b.charge(Usage(cost_usd=0.6))  # a round that overshot: 5.5 spent
    assert not b.ok()
    assert b.ensure_usd(0.5) == pytest.approx(0.6) and b.ok()
    assert b.usd_left() == pytest.approx(0.5)


def test_no_allowance_and_no_cap_change_nothing():
    b = Budget(max_usd=5.0, max_calls=None)
    b.charge(Usage(cost_usd=5.3))
    assert b.ensure_usd(0) == 0.0 and b.max_usd == 5.0 and not b.ok()
    unlimited = Budget(max_usd=None, max_calls=None)
    assert unlimited.ensure_usd(0.5) == 0.0 and unlimited.max_usd is None


def _ctx(spent: float, events: list, *, seconds: float | None = None):
    budget = Budget(max_usd=5.0, max_calls=None, max_seconds=seconds)
    budget.charge(Usage(cost_usd=spent))

    async def complete(user, *, system=None, schema=None, tag=None):
        events.append(("complete", {"tag": tag}))
        return SimpleNamespace(
            parsed=Out(answer="bare"), usage=Usage(cost_usd=0.1), cached=False, stop_reason="end"
        )

    return SimpleNamespace(
        budget=budget,
        llm=SimpleNamespace(complete=complete),
        trace=SimpleNamespace(log=lambda kind, **kw: events.append((kind, kw))),
    )


@pytest.fixture
def searching(monkeypatch):
    """A stage that has something to search and an engine that records its use."""
    used: list[str] = []

    class Engine:
        async def run(self, ctx, user, **kw):
            used.append(kw["tag"])
            return SimpleNamespace(usage=Usage(cost_usd=0.2), text="", stopped_by="tool")

    monkeypatch.setattr(stage, "will_search", lambda *a, **k: True)
    monkeypatch.setattr(stage, "stage_engine", lambda *a, **k: Engine())
    monkeypatch.setattr(stage, "from_call", lambda *a, **k: Out(answer="with tools"))
    return used


async def _close(ctx, params: dict):
    return await ask(
        ctx,
        param=lambda k, d=None: params.get(k, d),
        schema=Out,
        tool={"name": "submit_final"},
        tag="finalize",
        prompt=Prompt(system="s", user="u"),
        required=True,
    )


async def test_a_spent_budget_closes_without_tools_when_there_is_no_allowance(searching):
    events: list = []
    asked = await _close(_ctx(5.3, events), {})
    assert asked.parsed.answer == "bare" and searching == []
    assert not [k for k, _ in events if k == "budget.allowance"]


async def test_the_allowance_gives_a_spent_budget_its_tools_for_the_closing_stage(searching):
    events: list = []
    ctx = _ctx(5.3, events)
    asked = await _close(ctx, {"finalize_allowance_usd": 0.5})
    assert asked.parsed.answer == "with tools" and searching == ["finalize"]
    assert ctx.budget.max_usd == pytest.approx(5.8)
    (logged,) = [kw for k, kw in events if k == "budget.allowance"]
    assert logged["usd"] == pytest.approx(0.8) and logged["where"] == "finalize"


async def test_a_budget_with_enough_left_is_not_touched(searching):
    events: list = []
    ctx = _ctx(4.0, events)
    await _close(ctx, {"finalize_allowance_usd": 0.5})
    assert ctx.budget.max_usd == 5.0 and searching == ["finalize"]
    assert not [k for k, _ in events if k == "budget.allowance"]


async def test_the_allowance_does_not_extend_the_clock(searching):
    events: list = []
    ctx = _ctx(4.0, events, seconds=0.0)  # the hour is already up
    asked = await _close(ctx, {"finalize_allowance_usd": 0.5})
    assert asked.parsed.answer == "bare" and searching == []


async def test_only_a_required_stage_is_given_the_allowance(searching):
    events: list = []
    ctx = _ctx(5.3, events)
    asked = await ask(
        ctx,
        param=lambda k, d=None: {"explore_allowance_usd": 0.5}.get(k, d),
        schema=Out,
        tool={"name": "submit"},
        tag="explore",
        prompt=Prompt(system="s", user="u"),
    )
    assert asked is not None and ctx.budget.max_usd == 5.0 and not ctx.budget.ok()
    assert not [k for k, _ in events if k == "budget.allowance"]
