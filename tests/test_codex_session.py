"""Named codex sessions: one conversation across calls, resumed with `exec
resume`, charged the increase in the session's cumulative token counts.

Runs the engine's real call path against a stand-in codex binary that writes a
rollout the way codex 0.128 does (one file per session, cumulative
`total_token_usage`, a resume appending to the same file) and records each
command line."""

from __future__ import annotations

import json
import stat
import sys
from types import SimpleNamespace

import pytest

from sheldon.engines.codex.engine import CodexEngine

FAKE = r'''#!PYTHON
import json, os, sys, uuid, time
from pathlib import Path
argv = sys.argv[1:]
stdin = sys.stdin.read()
work = Path(os.getcwd())
with open(os.environ["FAKE_CODEX_LOG"], "a") as log:
    log.write(json.dumps({"argv": argv, "stdin": stdin}) + "\n")
out = Path(argv[argv.index("--output-last-message") + 1])
sessions = work / ".codex" / "sessions"
sessions.mkdir(parents=True, exist_ok=True)
step = {"input_tokens": 1000, "cached_input_tokens": 400, "output_tokens": 100}
if "resume" in argv:
    sid = argv[-2]
    path = next(sessions.glob(f"rollout-*-{sid}.jsonl"))
    last = [json.loads(l) for l in path.read_text().splitlines() if '"token_count"' in l][-1]
    total = {k: last["payload"]["info"]["total_token_usage"][k] + step[k] for k in step}
    if os.environ.get("FAKE_CODEX_FAIL_RESUME"):
        sys.exit(1)
    answer = "Here it is:\n```json\n" + json.dumps({"verdict": "resumed"}) + "\n```"
else:
    sid = str(uuid.uuid4())
    path = sessions / f"rollout-2026-11-13T00-00-00-{sid}.jsonl"
    path.write_text(json.dumps({"type": "session_meta", "payload": {"id": sid, "cwd": str(work)}}) + "\n")
    total = dict(step)
    answer = json.dumps({"verdict": "fresh"})
with open(path, "a") as f:
    f.write(json.dumps({"type": "event_msg", "payload": {"type": "token_count",
                        "info": {"total_token_usage": total}}}) + "\n")
time.sleep(0.05)
out.write_text(answer)
'''

TOOL = {"name": "submit_verdict", "input_schema": {"type": "object", "properties": {
    "verdict": {"type": "string"}}, "required": ["verdict"]}}


class _Budget:
    max_usd = None
    spent = SimpleNamespace(cost_usd=0.0)

    def __init__(self):
        self.charged = []

    def charge(self, usage):
        self.charged.append(usage)


def _ctx(tmp_path, session=None):
    events = []
    return SimpleNamespace(
        trace=SimpleNamespace(log=lambda kind, **kw: events.append((kind, kw)), path=None,
                              task_id="t", round=1),
        budget=_Budget(), tools=None, sandbox=None,
        scratch={"codex_session": session} if session else {},
        param=lambda k, d=None: d, events=events,
    )


@pytest.fixture
def codex(tmp_path, monkeypatch):
    binary = tmp_path / "codex"
    binary.write_text(FAKE.replace("#!PYTHON", f"#!{sys.executable}"))
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_CODEX_LOG", str(log))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    engine = CodexEngine(binary=str(binary), cwd=str(tmp_path / "work"), rates=[2.0, 12.0])
    return engine, (lambda: [json.loads(x) for x in log.read_text().splitlines()])


async def test_a_named_session_is_resumed_and_charged_the_increase(tmp_path, codex):
    engine, calls = codex
    ctx = _ctx(tmp_path, session="r1")
    first = await engine.run(ctx, "test these", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="a")
    second = await engine.run(ctx, "now compare them", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="b")
    one, two = calls()
    assert one["argv"][:2] == ["exec", "--skip-git-repo-check"] and "--output-schema" in one["argv"]
    sid = ctx.scratch["codex_sessions"]["r1"]["id"]
    assert two["argv"][:2] == ["exec", "resume"] and two["argv"][-2:] == [sid, "-"]
    assert "--output-schema" not in two["argv"] and "--cd" not in two["argv"]
    assert 'sandbox_mode="workspace-write"' in two["argv"]
    # the shape is said in the message, and the fenced reply is parsed
    assert "now compare them" in two["stdin"] and '"verdict"' in two["stdin"]
    assert second.tool_calls[0].input == {"verdict": "resumed"} and first.tool_calls[0].input == {"verdict": "fresh"}
    # each call is charged its own tokens, not the session's running total
    assert (second.usage.input_tokens, second.usage.cache_read_tokens, second.usage.output_tokens) == (600, 400, 100)
    assert first.usage.cost_usd == pytest.approx(second.usage.cost_usd)
    assert ctx.scratch["codex_sessions"]["r1"]["totals"] == [1200, 200, 800]


async def test_without_a_session_name_every_call_is_fresh(tmp_path, codex):
    engine, calls = codex
    ctx = _ctx(tmp_path)
    await engine.run(ctx, "one", tag="a")
    await engine.run(ctx, "two", tag="b")
    assert [c["argv"][1] for c in calls()] == ["--skip-git-repo-check", "--skip-git-repo-check"]
    assert "codex_sessions" not in ctx.scratch or not ctx.scratch["codex_sessions"]


async def test_a_failed_resume_is_made_again_as_a_fresh_session(tmp_path, codex, monkeypatch):
    engine, calls = codex
    ctx = _ctx(tmp_path, session="r1")
    await engine.run(ctx, "test these", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="a")
    old = ctx.scratch["codex_sessions"]["r1"]["id"]
    monkeypatch.setenv("FAKE_CODEX_FAIL_RESUME", "1")
    again = await engine.run(ctx, "now compare them", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="b")
    kinds = [c["argv"][1] for c in calls()]
    assert kinds == ["--skip-git-repo-check", "resume", "--skip-git-repo-check"]
    assert again.tool_calls[0].input == {"verdict": "fresh"}
    assert ctx.scratch["codex_sessions"]["r1"]["id"] != old
    assert any(k == "engine.resume_failed" for k, _ in ctx.events)
    # the fresh retry got the caller's prompt, without the shape said for the resume
    assert calls()[2]["stdin"].count("Answer format") == 0


async def test_a_named_session_needs_a_kept_working_directory(tmp_path, codex):
    engine, _ = codex
    bare = CodexEngine(binary=engine.param("binary"))
    with pytest.raises(RuntimeError, match="cwd"):
        await bare.run(_ctx(tmp_path, session="r1"), "x", tag="a")


async def test_session_schema_message_states_the_shape_on_the_opening_call_too(tmp_path, codex):
    """With `--output-schema` on the opening call and none on a resume, the
    two share no cached prefix; `message` makes every request of the session
    alike by saying the shape in the message from the start."""
    engine, calls = codex
    said = CodexEngine(**{**engine.params, "session_schema": "message"})
    ctx = _ctx(tmp_path, session="r1")
    first = await said.run(ctx, "test these", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="a")
    second = await said.run(ctx, "now compare them", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="b")
    one, two = calls()
    assert one["argv"][:2] == ["exec", "--skip-git-repo-check"] and two["argv"][:2] == ["exec", "resume"]
    assert "--output-schema" not in one["argv"] and "--output-schema" not in two["argv"]
    assert one["stdin"].count("Answer format") == 1 and two["stdin"].count("Answer format") == 1
    assert first.tool_calls[0].input == {"verdict": "fresh"} and first.stopped_by == "submit_verdict"
    assert second.tool_calls[0].input == {"verdict": "resumed"}
    starts = [kw for k, kw in ctx.events if k == "engine.start"]
    assert [s["schema_in_message"] for s in starts] == [True, True]
    assert [s["schema"] for s in starts] == ["submit_verdict", "submit_verdict"]


async def test_session_schema_flag_is_the_default(tmp_path, codex):
    engine, calls = codex
    ctx = _ctx(tmp_path, session="r1")
    await engine.run(ctx, "test these", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="a")
    await engine.run(ctx, "now compare them", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="b")
    one, two = calls()
    assert "--output-schema" in one["argv"] and one["stdin"].count("Answer format") == 0
    assert [kw["schema_in_message"] for k, kw in ctx.events if k == "engine.start"] == [False, True]


async def test_session_schema_message_leaves_calls_outside_a_session_alone(tmp_path, codex):
    engine, calls = codex
    said = CodexEngine(**{**engine.params, "session_schema": "message"})
    ctx = _ctx(tmp_path)
    await said.run(ctx, "one", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="a")
    (one,) = calls()
    assert "--output-schema" in one["argv"] and one["stdin"].count("Answer format") == 0


async def test_session_schema_message_says_the_shape_once_on_a_fresh_retry(tmp_path, codex, monkeypatch):
    engine, calls = codex
    said = CodexEngine(**{**engine.params, "session_schema": "message"})
    ctx = _ctx(tmp_path, session="r1")
    await said.run(ctx, "test these", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="a")
    monkeypatch.setenv("FAKE_CODEX_FAIL_RESUME", "1")
    again = await said.run(ctx, "now compare them", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="b")
    retry = calls()[2]
    assert retry["argv"][1] == "--skip-git-repo-check" and "--output-schema" not in retry["argv"]
    assert retry["stdin"].count("Answer format") == 1
    assert again.tool_calls[0].input == {"verdict": "fresh"}


async def test_an_unknown_session_schema_is_refused(tmp_path, codex):
    engine, _ = codex
    odd = CodexEngine(**{**engine.params, "session_schema": "prompt"})
    with pytest.raises(ValueError, match="session_schema"):
        await odd.run(_ctx(tmp_path, session="r1"), "x", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="a")


async def test_an_instructions_file_replaces_codexs_own_on_every_call_of_a_session(tmp_path, codex):
    engine, calls = codex
    text = tmp_path / "investigator.md"
    text.write_text("You are an investigator.\n")
    ours = CodexEngine(binary=engine.param("binary"), cwd=engine.param("cwd"), rates=[2.0, 12.0],
                       instructions_file=str(text))
    ctx = _ctx(tmp_path, session="r1")
    await ours.run(ctx, "explore", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="a")
    await ours.run(ctx, "test", extra_tools=[TOOL], stop_on={"submit_verdict"}, tag="b")
    one, two = calls()
    work = ctx.scratch["codex_sessions"]["r1"]["work"]
    copy = f"{work}/.codex/sheldon_instructions.md"
    setting = f'model_instructions_file="{copy}"'
    # the same file, inside the call's own directory, on the opening call and the resume
    assert setting in one["argv"] and setting in two["argv"] and two["argv"][:2] == ["exec", "resume"]
    assert open(copy).read() == "You are an investigator.\n"
    assert ours._instructions_id().startswith("investigator.md@")


async def test_without_an_instructions_file_codexs_own_stand(tmp_path, codex):
    engine, calls = codex
    await engine.run(_ctx(tmp_path), "one", tag="a")
    assert not [a for a in calls()[0]["argv"] if "model_instructions_file" in a]
    assert engine._instructions_id() is None


async def test_a_missing_instructions_file_is_an_error(tmp_path, codex):
    engine, _ = codex
    bad = CodexEngine(binary=engine.param("binary"), cwd=engine.param("cwd"),
                      instructions_file=str(tmp_path / "nope.md"))
    with pytest.raises(RuntimeError, match="instructions_file"):
        await bad.run(_ctx(tmp_path), "x", tag="a")
