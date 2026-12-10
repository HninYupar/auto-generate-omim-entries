"""The runner's per-task hooks: prepare before anything is built for the task,
release whatever happens after, and a failed prepare as that task's error."""

from __future__ import annotations

import json

import pytest

from sheldon import smoke
from sheldon.core.config import Config
from sheldon.core.io import opaque_name, read_jsonl
from sheldon.core.llm import FakeLLM
from sheldon.runner import run_dir, run_experiment


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    smoke.write_synthetic_tasks(tmp_path)
    monkeypatch.setenv("SHELDON_RUNS", str(tmp_path / "runs"))

    def make(tag: str, **kw) -> Config:
        base = dict(
            benchmark=smoke.BENCHMARK,
            method="direct",
            split="eval",
            cache=False,
            resume=False,
            max_rounds=2,
            max_usd=None,
            tag=tag,
            concurrency=1,
            params={
                "benchmark_opts": {"root": str(tmp_path / smoke.BENCHMARK), "allow_code_exec": True}
            },
        )
        return Config(**{**base, **kw})

    return make


def llm() -> FakeLLM:
    return FakeLLM(responder=smoke.scripted, tool_responder=smoke.scripted_tools)


def events(run) -> list[dict]:
    return [
        json.loads(line)
        for f in (run / "traces").glob("*.jsonl")
        for line in f.read_text().splitlines()
    ]


async def test_prepare_comes_before_the_tools_and_release_after_scoring(cfg, monkeypatch):
    log: list[tuple[str, str]] = []
    probes, score = smoke.SmokeGrid.probes, smoke.SmokeGrid.score

    async def prepare(self, task):
        log.append(("prepare", task.id))

    async def release(self, task):
        log.append(("release", task.id))

    def spy_probes(self, task):
        log.append(("probes", task.id))
        return probes(self, task)

    async def spy_score(self, task, pred, ctx):
        log.append(("score", task.id))
        return await score(self, task, pred, ctx)

    for name, fn in (
        ("prepare", prepare),
        ("release", release),
        ("probes", spy_probes),
        ("score", spy_score),
    ):
        monkeypatch.setattr(smoke.SmokeGrid, name, fn)
    c = cfg("order")
    await run_experiment(c, llm=llm())
    ids = [t for kind, t in log if kind == "prepare"]
    assert len(ids) == 3
    for tid in ids:
        assert [kind for kind, t in log if t == tid] == ["prepare", "probes", "score", "release"]
    assert all(not p.get("error") for p in read_jsonl(run_dir(c) / "predictions.jsonl"))


async def test_a_failed_prepare_is_that_tasks_error_and_not_the_runs(cfg, monkeypatch):
    prepared, released, started, scored = [], [], [], []
    probes, score = smoke.SmokeGrid.probes, smoke.SmokeGrid.score

    async def prepare(self, task):
        prepared.append(task.id)
        if len(prepared) == 1:
            raise TimeoutError("environment did not come up")

    async def release(self, task):
        released.append(task.id)

    def spy_probes(self, task):
        started.append(task.id)
        return probes(self, task)

    async def spy_score(self, task, pred, ctx):
        scored.append(task.id)
        return await score(self, task, pred, ctx)

    for name, fn in (
        ("prepare", prepare),
        ("release", release),
        ("probes", spy_probes),
        ("score", spy_score),
    ):
        monkeypatch.setattr(smoke.SmokeGrid, name, fn)
    c = cfg("prepfail")
    await run_experiment(c, llm=llm())
    run = run_dir(c)
    preds = {p["task_id"]: p for p in read_jsonl(run / "predictions.jsonl")}
    scores = {s["task_id"]: s for s in read_jsonl(run / "scores.jsonl")}
    bad = prepared[0]
    assert len(preds) == len(scores) == 3
    assert preds[bad]["error"].startswith("prepare: TimeoutError")
    assert (
        scores[bad]["score"] == 0.0 and "did not come up" in scores[bad]["detail"]["prepare_error"]
    )
    assert bad not in started and bad not in scored and released.count(bad) == 1
    for tid in preds:
        if tid != bad:
            assert not preds[tid].get("error") and tid in scored and released.count(tid) == 1
    assert [e.get("kind") for e in events(run)].count("prepare.error") == 1


async def test_release_runs_when_scoring_fails_and_its_own_failure_is_only_logged(cfg, monkeypatch):
    released = []

    async def release(self, task):
        released.append(task.id)
        raise OSError("teardown failed")

    async def score(self, task, pred, ctx):
        raise RuntimeError("judge down")

    monkeypatch.setattr(smoke.SmokeGrid, "release", release)
    monkeypatch.setattr(smoke.SmokeGrid, "score", score)
    c = cfg("relfail")
    await run_experiment(c, llm=llm())
    run = run_dir(c)
    assert len(set(released)) == 3
    assert len(list(read_jsonl(run / "predictions.jsonl"))) == 3
    kinds = [e.get("kind") for e in events(run)]
    assert kinds.count("release.error") == 3 and kinds.count("score.error") == 3


async def test_what_prepare_brought_up_is_released_when_the_tasks_tools_cannot_be_built(
    cfg, monkeypatch
):
    released = []

    async def release(self, task):
        released.append(task.id)

    def broken_probes(self, task):
        raise RuntimeError("no tools for this task")

    monkeypatch.setattr(smoke.SmokeGrid, "release", release)
    monkeypatch.setattr(smoke.SmokeGrid, "probes", broken_probes)
    with pytest.raises(RuntimeError, match="no tools for this task"):
        await run_experiment(cfg("buildfail"), llm=llm())
    assert len(released) >= 1


async def test_every_folder_of_a_task_carries_its_opaque_name(cfg):
    c = cfg("folders")
    await run_experiment(c, llm=llm())
    run = run_dir(c)
    mapping = json.loads((run / "task_folders.json").read_text())
    assert len(mapping) == 3 and all(folder == opaque_name(tid) for tid, folder in mapping.items())
    for sub in ("workspace", "retrievals"):
        names = {p.name for p in (run / sub).iterdir()} if (run / sub).exists() else set()
        assert names <= set(mapping.values())


def test_the_proxys_charge_is_the_final_cost_and_the_table_runs_the_budget():
    from types import SimpleNamespace

    from sheldon.core.llm import OpenAIBackend, estimate_cost

    details = SimpleNamespace(cached_tokens=4000, cache_write_tokens=200)
    resp = SimpleNamespace(
        model="gpt-5.6-terra",
        usage=SimpleNamespace(
            prompt_tokens=4300, completion_tokens=10, prompt_tokens_details=details
        ),
    )
    u = OpenAIBackend._usage(resp, {"x-litellm-response-cost": "0.00123"})
    assert (u.input_tokens, u.cache_read_tokens, u.cache_write_tokens) == (100, 4000, 200)
    assert u.cost_usd == pytest.approx(estimate_cost("gpt-5.6-terra", u))
    assert u.cost_usd == pytest.approx((100 * 2.0 + 4000 * 0.2 + 200 * 2.5 + 10 * 12) / 1e6)
    assert u.final == pytest.approx(0.00123)
    no_header = OpenAIBackend._usage(resp, None)
    assert no_header.final_usd is None and no_header.final == no_header.cost_usd
    total = u + no_header
    assert total.final == pytest.approx(0.00123 + no_header.cost_usd)
    assert total.to_dict()["final_usd"] == pytest.approx(total.final, abs=1e-6)


def test_codex_prices_cached_input_and_writes_the_uncached_part():
    from sheldon.engines.codex.engine import DEFAULT_RATES, codex_cost

    assert DEFAULT_RATES == (2.00, 12.00)
    cost = codex_cost(uncached=1_000_000, output=100_000, cached=10_000_000, rates=(2.0, 12.0))
    assert cost == pytest.approx(1.0 * 2.0 * 1.25 + 10.0 * 0.2 + 0.1 * 12.0)


def test_the_codex_spend_note_can_leave_out_the_urge_to_spend_it_all():
    from sheldon.engines.codex.engine import _budget_prompt

    assert _budget_prompt(4.84).endswith("forfeits the remainder, so keep working until it does.")
    plain = _budget_prompt(4.84, urge=False)
    assert plain.endswith("forfeits the remainder.") and "keep working" not in plain
