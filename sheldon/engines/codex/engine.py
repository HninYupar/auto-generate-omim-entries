"""Codex CLI as an engine — an external coding agent doing the reasoning step.

Written against the working invocation in `graph-search-sliders/src/codex_exec.py`,
which is the reference for the details that are easy to get wrong:

  - the prompt goes in on **stdin** (`-`), never as an argv element; a long
    prompt overflows the ~128KB argv limit and dies as "Argument list too long"
  - `--cd` must be **absolute**
  - `--output-last-message` is how you get the final text back; parsing the
    JSON event stream is guesswork by comparison
  - `--output-schema` constrains that final message to JSON, which is what makes
    the falsifier's `submit_verdict` work here at all
  - `model_reasoning_effort` on the command line is not what reaches the
    model: for the endpoint `_provider_config` sets up, codex's requests carry
    no effort at any setting, and are the same with the flag and without it.
    The default effort, `default`, passes no flag
  - `web_search` is rejected at `model_reasoning_effort=minimal` (Azure 400), so
    a call with web search on floors the effort at `low`
  - codex's web search is on unless switched off, and `tools.web_search=false`
    alone does not switch it off: see `WEB_SEARCH_OFF`
  - `VIRTUAL_ENV` must be dropped, or Codex inherits this repo's venv

**Not verified end to end from here** — no Codex binary was available. `check()`
looks for it; treat the first real run as a debugging session.

Two structural caveats for comparisons:

  - **Codex brings its own tools, on top of ours.** `ctx.tools` is served to it
    over MCP (see `probe_server.py`), so it is offered the identical probe set
    every other method gets — the same objects, so a shared per-task budget stays
    shared. What no configuration removes is its own shell and file access, so
    the invariant holds in one direction only: codex is never offered *less*.
    Still tag it separately. `-p engine_params.serve_probes=false` is the control
    that measures codex with nothing but its own tools.
  - **Its calls never touch our cache.** Cost is recovered afterwards from the
    session rollout so the budget is still charged, but a cache hit is
    impossible and re-running is never free.
  - **`max_usd` cannot stop an exec from the outside** -- cost is read back
    when the exec returns, so a single call can overrun the task budget by
    however much it likes. With
    `engine_params.usd_watchdog: true`, `_spawn` polls the session rollout
    while codex runs and kills the process group at the remaining budget, the
    way graph-search-sliders' `usd_cap` does; codex is told the limit in the
    prompt so it can pace itself. Opt-in, because turning it on changes what a
    codex run produces and the arm has to say so.

**Its own system prompt.** Codex opens every session with about 21k characters
of base instructions ("You are a coding agent running in the Codex CLI...").
`engine_params.instructions_file` replaces them with a file of ours, through
`model_instructions_file`; the tools and the sandbox rules are sent apart from
them and are unchanged. The file is copied into the call's working directory,
which is the one place an isolated codex can read, and every call of a session
carries the same one, so a resume still reads the session from the cache.
Unset, codex's own instructions stand.

**Named sessions.** A method that puts `codex_session` (a name) in
`ctx.scratch` asks for one codex conversation across calls: the first call
under a name is an ordinary `exec` and is remembered (its working directory
and session id, in `ctx.scratch["codex_sessions"]`); every later call under
the name is `codex exec resume <id> -` in that directory, the new prompt sent
as the next user message. A resumed session appends to the same rollout, whose
token totals are cumulative, so a call is charged the increase since the last
one. `resume` in codex 0.128 has no `--output-schema`, `--sandbox` or `--cd`:
the sandbox mode goes in as config, and the answer's JSON shape is stated in
the message and parsed out of the reply. A resume that fails is retried once
as a fresh session, which is why the prompts sent this way are self-contained.

`engine_params.session_schema` says how the call that opens a named session is
given its answer shape: `flag` (the default) passes `--output-schema`, as any
other call does; `message` states it in the message, as a resume has to. The
schema is sent ahead of the rest of the request, so with `flag` the opening
call and its resumes share no cached prefix: the first request of the first
resume re-reads the whole session at the uncached price (measured: 0 of 17k
tokens cached, against all but ~120 with `message`). `message` gives up the
API's enforcement of the shape on the opening call for that. Calls outside a
named session are not affected.
"""

from __future__ import annotations

import asyncio
import glob
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

from sheldon.core import isolation
from sheldon.core.io import REPO_ROOT, opaque_name
from sheldon.core.llm import ToolCall
from sheldon.core.netjail import NetJail, local_ports
from sheldon.core.registry import engines
from sheldon.core.types import RunContext, Usage
from sheldon.engines.base import Engine, EngineResult
from sheldon.engines.codex.probe_server import ProbeBridge

#: Read-only, no network, no web search. For pure reasoning steps.
MODE_REASON = "reason"
#: Workspace-write plus network for its commands; Codex's own web search too
#: when the run allows the web (`params.web_tools`).
MODE_RESEARCH = "research"

#: The setting that removes codex's web search tool. `tools.web_search=false`
#: alone leaves it available. The search runs at the model provider, so
#: neither codex's sandbox nor ours stops it; only this does.
WEB_SEARCH_OFF = 'web_search="disabled"'

_TOKENS_RE = re.compile(r"tokens\s+used\s*\n\s*([\d,]+)", re.IGNORECASE)

#: `_spawn` return code for "killed at the task's spend cap". Distinct from a
#: timeout (-1) because it is the harness's budget doing its job, not a hang.
BUDGET_EXIT = -2

#: `_spawn` return code for "killed at the wall-clock limit".
TIMEOUT_EXIT = -1

#: Seconds a shim call waits on the probe bridge. Raise it with
#: `engine_params.probe_timeout` wherever a probe runs longer than this; a
#: probe that outlives it still runs and is still charged, and only the answer
#: is lost.
SHIM_TIMEOUT = 300.0

#: What `codex-loop`'s Stop hook reads from the workspace. Same name on both
#: sides by construction: the hook defines it too, and a rename here without
#: one there is a loop that silently runs on the hook's defaults.
LOOP_FILE = "sheldon_loop.json"


@engines.register("codex")
class CodexEngine(Engine):
    name = "codex"
    blurb = "external Codex CLI (brings its own tools)"
    brings_own_tools = True

    async def run(
        self,
        ctx: RunContext,
        prompt: str,
        *,
        system: str | None = None,
        extra_tools: list[dict[str, Any]] | None = None,
        stop_on: set[str] | None = None,
        max_steps: int | None = None,
        model: str | None = None,
        tag: str = "",
    ) -> EngineResult:
        problems = self.check()
        if problems:
            ctx.trace.log("engine.unavailable", engine=self.name, problems=problems)
            return EngineResult(text="", stopped_by="unavailable")

        # When the caller wants a specific tool called (the falsifier's
        # submit_verdict), constrain the final message to that tool's schema.
        # Codex cannot call our probes, but it can be made to answer in shape.
        schema, schema_name = _terminal_schema(extra_tools, stop_on)

        # Serve `ctx.tools` over MCP so codex is offered the same probes as
        # every other method. Without it a codex run measures a different agent
        # *and* a different toolbox, and the two cannot be told apart.
        serve = bool(ctx.tools) and bool(self.param("serve_probes", True))
        bridge = (
            ProbeBridge(ctx.tools, asyncio.get_running_loop(), trace=ctx.trace,
                        timeout=float(self.param("probe_timeout", SHIM_TIMEOUT)))
            if serve else None
        )

        # `codex-loop` runs the belief loop inside this one exec: a Stop hook
        # keeps the turn going stage by stage, and the falsifier is a spawned
        # role. The method leaves everything the hook needs in `ctx.scratch`;
        # this engine only attaches it. A side channel, and deliberately the
        # one engine that already is one -- codex brings its own tools, so a
        # hook on its turn loop is a property of this agent, not a probe.
        loop = (getattr(ctx, "scratch", None) or {}).get("codex_loop")
        # A named session (see the module docstring): resume it if this task
        # has started it, else start it and remember it.
        session_key = (getattr(ctx, "scratch", None) or {}).get("codex_session")
        asked_prompt = prompt
        if session_key and not self.param("cwd"):
            # Without a configured `cwd` the working directory is a temporary
            # one, gone when the call returns, and the session with it.
            raise RuntimeError("a named codex session needs engine_params.cwd: the session "
                               "lives in its working directory")
        held = ctx.scratch.setdefault("codex_sessions", {}).get(session_key) if session_key else None

        with tempfile.TemporaryDirectory(prefix="sheldon-codex-") as tmp:
            work = Path(held["work"]) if held else self._workspace(ctx, tmp, tag)
            task_dir = Path(tmp)
            prompt_file = task_dir / "prompt.txt"
            prompt_file.write_text(f"{system}\n\n{prompt}" if system else prompt, encoding="utf-8")
            out_file = task_dir / "out.txt"
            if loop:
                # The hook reads this from codex's cwd: the situation and the
                # deliverable already separated, and every knob, so nothing
                # about the loop is decided by the hook's own environment.
                (work / LOOP_FILE).write_text(
                    json.dumps({k: v for k, v in loop.items()
                                if k not in ("hook", "python", "role_file", "role_name")}),
                    encoding="utf-8",
                )
                ctx.trace.log(
                    "engine.loop", engine=self.name, hook=loop["hook"],
                    state_dir=loop["state_dir"], falsifier_mode=loop.get("falsifier_mode"),
                )
            mcp_url = bridge.start() if bridge is not None else None
            transport = str(self.param("probe_transport", "python"))
            # MCP is offered but codex will not call it without dropping its
            # sandbox (see `_argv`). The python transport reaches the identical
            # bridge through codex's *shell*, which is ungated in
            # workspace-write mode -- same objects, same budgets, sandbox kept.
            if mcp_url and transport in ("python", "both"):
                (work / "sheldon_probes.py").write_text(
                    self._shim_for(ctx.tools, mcp_url), encoding="utf-8"
                )
                prompt = f"{prompt}\n\n{_shim_prompt(ctx.tools)}"
                prompt_file.write_text(
                    f"{system}\n\n{prompt}" if system else prompt, encoding="utf-8"
                )
            usd_cap = self._usd_cap(ctx)
            if usd_cap is not None:
                prompt = f"{prompt}\n\n{_budget_prompt(usd_cap, bool(self.param('spend_urge', True)))}"
                prompt_file.write_text(
                    f"{system}\n\n{prompt}" if system else prompt, encoding="utf-8"
                )
            if mcp_url:
                ctx.trace.log(
                    "engine.probes",
                    engine=self.name,
                    url=mcp_url,
                    transport=transport,
                    offered=sorted(ctx.tools.probes),
                )
            # `resume` takes no --output-schema, so a resumed call's answer
            # shape goes in the message; `session_schema: message` puts the
            # opening call's there too (see the module docstring).
            shape_in_message = schema is not None and bool(session_key) and (
                bool(held) or self._session_schema() == "message")
            if shape_in_message:
                prompt = f"{prompt}\n\n{_shape_prompt(schema)}"
                prompt_file.write_text(
                    f"{system}\n\n{prompt}" if system else prompt, encoding="utf-8"
                )
            if held:
                if loop:
                    raise RuntimeError("a named codex session cannot run codex-loop")
                argv = self._resume_argv(held["id"], model, out_file,
                                         web=bool(ctx.param("web_tools", False)), work=work)
            else:
                argv = self._argv(
                    task_dir,
                    work,
                    model,
                    None if shape_in_message else schema,
                    out_file,
                    mcp_url if transport in ("mcp", "both") else None,
                    loop=loop,
                    web=bool(ctx.param("web_tools", False)),
                )
            sandbox = self._sandbox(ctx)
            jail: NetJail | None = None
            if sandbox is not None:
                if loop:
                    raise RuntimeError(
                        "codex-loop runs a Stop hook from the repo, which an isolated "
                        "codex cannot see; run it without benchmark_opts.isolate"
                    )
                prefix: list[str] = []
                if not sandbox.network:
                    # A network namespace of its own. Carried in, and nothing
                    # else: the model endpoint, the probe bridge, and the
                    # localhost services the benchmark declares in the sandbox
                    # environment (sheldon.core.netjail). The API key stays out
                    # here with the model proxy; codex is given the jail's
                    # token for this call in its place.
                    ports = [urllib.parse.urlsplit(mcp_url).port] if mcp_url else []
                    ports += [p for p in local_ports(dict(sandbox.env)) if p not in ports]
                    jail = NetJail([p for p in ports if p], _model_endpoint(argv),
                                   os.environ.get("OPENAI_API_KEY") or None)
                    await jail.start()
                    argv = _through_proxy(argv, jail.model_base_url)
                    prefix = jail.command([])
                    ctx.trace.log(
                        "engine.network", engine=self.name, network=False,
                        carried=[*jail.ports, *([jail.model_port] if jail.model_port else [])],
                    )
                argv = self._isolate(
                    argv, sandbox, work, task_dir, _task_workspace(ctx),
                    prefix=prefix, extra_writable=[jail.dir] if jail is not None else [],
                    key=jail.token if jail is not None else None,
                )
                ctx.trace.log(
                    "engine.isolated", engine=self.name, tag=tag,
                    read_only=list(sandbox.read_only), writable=list(sandbox.writable),
                    network=sandbox.network, env=isolation.redact_env(sandbox.env),
                    workspace=str(_task_workspace(ctx) or ""),
                )
            # What this call was given, before it runs: the prompt as sent, the
            # model and its settings, the sandbox, whether its commands had the
            # network, what it was asked to return. The transcript repeats some
            # of it, but a reader of the trace should not need a second file to
            # know what the agent was told and what it could do.
            ctx.trace.log(
                "engine.start", engine=self.name, tag=tag,
                prompt=prompt_file.read_text(encoding="utf-8"),
                session=session_key, resumed=bool(held),
                schema_in_message=shape_in_message,
                **self._describe(
                    model, schema_name, sandbox, mcp_url, work,
                    web=bool(ctx.param("web_tools", False)),
                ),
            )
            since = time.time() - 5.0
            before = tuple(held["totals"]) if held else (0, 0, 0)

            try:
                code, stderr = await self._spawn(
                    argv, prompt_file, task_dir, work, usd_cap=usd_cap, since=since, before=before,
                    timeout=float(loop["timeout"]) if loop and loop.get("timeout") else None,
                    extra_env=(
                        {"SHELDON_CODEX_STATE_DIR": str(loop["state_dir"])} if loop else None
                    ),
                )
            finally:
                if bridge is not None:
                    bridge.stop()
                if jail is not None:
                    jail.stop()

            # Read inside the block. `out_file` lives in the temporary
            # directory, so reading after the dedent finds it already deleted —
            # which silently returned empty text from every codex run ever made,
            # exit code 0 and all.
            text = out_file.read_text(encoding="utf-8").strip() if out_file.exists() else ""
            usage = self._recover_usage(work, since, task_dir, before=before)
            if session_key:
                totals = _tokens_for_workspace(work, 0.0)
                rollout = _latest_rollout(work, 0.0)
                sid = held["id"] if held else (_session_id(rollout) if rollout else None)
                if sid and code == 0 and text:
                    ctx.scratch["codex_sessions"][session_key] = {
                        "work": str(work), "id": sid, "totals": list(totals)}
            self._keep_transcript(ctx, task_dir, tag, work=work, since=since)
            # Codex unpacks its plugins into CODEX_HOME/.tmp on every start,
            # about 98 MB a call. A configured work directory is kept for
            # inspection; the unpacked copy is not, or a long run fills the
            # disk with identical copies.
            shutil.rmtree(work / ".codex" / ".tmp", ignore_errors=True)

        ctx.budget.charge(usage)

        if code == BUDGET_EXIT:
            # Not an error: the harness stopped it. Whatever it produced stands,
            # and on a benchmark scored from the environment the result is
            # untouched by the kill.
            ctx.trace.log(
                "engine.budget_stop",
                engine=self.name,
                usd=round(usage.cost_usd, 4),
                cap=round(usd_cap or 0.0, 4),
                why=stderr,
                probe_calls=len(bridge.calls) if bridge is not None else 0,
            )
            return EngineResult(text=text, usage=usage, stopped_by="budget:usd", iterations=1)

        # A stage the wall clock ended is not a stage that finished. What it
        # wrote before the kill is kept, and the result says `timeout`, so the
        # trace and the run log tell a cut stage from a done one. Loud on
        # purpose: a run whose stages were all cut at the limit otherwise
        # reads, from its results, like a run whose stages were shallow.
        timed_out = code == TIMEOUT_EXIT and str(stderr).startswith("timeout")
        if timed_out:
            print(
                f"!! TIMEOUT [{getattr(ctx.trace, 'task_id', '?')}] {tag or 'step'}: "
                f"codex killed after {stderr.split()[-1]}, {len(text)} chars of output kept, "
                f"${usage.cost_usd:.2f} spent",
                file=sys.stderr, flush=True,
            )
            ctx.trace.log(
                "stage.timeout", engine=self.name, tag=tag, chars=len(text),
                usd=round(usage.cost_usd, 4), stderr=stderr[-200:],
            )
        if not text and held and not timed_out:
            # A resume that came back with nothing: drop the session and make
            # the call fresh, with the same self-contained prompt.
            ctx.trace.log("engine.resume_failed", engine=self.name, tag=tag, session=session_key,
                          code=code, stderr=stderr[-400:])
            ctx.scratch["codex_sessions"].pop(session_key, None)
            again = await self.run(ctx, asked_prompt, system=system, extra_tools=extra_tools, stop_on=stop_on,
                                   max_steps=max_steps, model=model, tag=tag)
            again.usage = usage + again.usage
            return again
        if not text:
            # A paid call that produced nothing is a failure whatever the exit
            # code says, and saying so is the difference between a broken engine
            # and a method that looks like it declined to answer.
            ctx.trace.log(
                "engine.error",
                engine=self.name,
                code=code,
                usd=round(usage.cost_usd, 4),
                stderr=stderr[-600:],
                probe_calls=len(bridge.calls) if bridge is not None else 0,
            )
            return EngineResult(
                text="", usage=usage,
                stopped_by="timeout:no_output" if timed_out else f"exit{code}:no_output",
            )

        calls: list[ToolCall] = []
        stopped_by = "timeout" if timed_out else "end_turn"
        if schema_name and text:
            try:
                calls.append(ToolCall(name=schema_name,
                                      input=json.loads(_unfence(text) if shape_in_message else text)))
                stopped_by = f"timeout:{schema_name}" if timed_out else schema_name
            except json.JSONDecodeError:
                ctx.trace.log("engine.schema_miss", engine=self.name, chars=len(text))

        probe_calls = list(bridge.calls) if bridge is not None else []
        ctx.trace.log(
            "engine.codex",
            tag=tag, session=session_key, resumed=bool(held),
            input_tokens=usage.input_tokens, cache_read_tokens=usage.cache_read_tokens,
            output_tokens=usage.output_tokens,
            chars=len(text),
            usd=round(usage.cost_usd, 4),
            probe_calls=len(probe_calls),
            probes_used=sorted(set(probe_calls)),
        )
        return EngineResult(
            text=text, usage=usage, tool_calls=calls, stopped_by=stopped_by, iterations=1
        )

    # -- invocation --------------------------------------------------------

    def _workspace(self, ctx: RunContext, tmp: str, tag: str) -> Path:
        """A working directory of this call's own, even under a configured `cwd`.

        Concurrent tasks used to share the configured directory outright, and
        each wrote its own `sheldon_probes.py` there — same path, different
        bridge URL — so whichever landed second silently rerouted the other
        task's probe calls to its own bridge: retrievals recorded against the
        wrong task, and the wrong task's budget charged. A subdirectory per
        engine call keeps what `cwd` is for (disposable, inspectable after the
        run) and also makes `_recover_usage` exact, since rollouts are matched
        by cwd. Named by the task's opaque name, never its id: codex puts its
        cwd in every prompt, and a task id can describe the answer. The uuid
        keeps two same-tag calls within one task apart.
        """
        base = self.param("cwd")
        if not base:
            return Path(tmp).resolve()
        # Relative to the checkout, not to the caller's shell: a config naming
        # `scratch/codex-work` has to mean the same directory however the run was
        # launched, and `../scratch/...` would put it outside the repo entirely.
        base = Path(base)
        if not base.is_absolute():
            base = REPO_ROOT / base
        stem = opaque_name(str(getattr(ctx.trace, "task_id", None) or "task"))
        work = (Path(base) / f"{stem}--{tag or 'step'}--{uuid.uuid4().hex[:6]}").resolve()
        work.mkdir(parents=True, exist_ok=True)
        return work

    #: The run's effort names as codex spells them. `default` is no effort:
    #: no flag is passed. Codex has no `max`; its top is `xhigh`.
    EFFORTS = {"default": None, "minimal": "minimal", "low": "low", "medium": "medium",
               "high": "high", "xhigh": "xhigh", "max": "xhigh"}

    def _effort(self, web_search: bool) -> str | None:
        """The reasoning effort codex is told to use, or None to tell it none.

        `engine_params.reasoning` when set; otherwise the run's `effort`, which
        the runner passes in as `reasoning` so one setting governs the loop's
        own calls and the agent alike. `default` is no effort at all. `minimal`
        is floored at `low` when web search is on: Azure rejects web_search at
        minimal.
        """
        raw = str(self.param("reasoning", "default") or "default").lower()
        if raw not in self.EFFORTS:
            raise ValueError(f"unknown reasoning effort {raw!r}; one of {sorted(self.EFFORTS)}")
        effort = self.EFFORTS[raw]
        if web_search and effort == "minimal":
            effort = "low"
        return effort

    SESSION_SCHEMA = ("flag", "message")

    def _session_schema(self) -> str:
        """How a named session's opening call is given its answer shape."""
        how = str(self.param("session_schema", "flag"))
        if how not in self.SESSION_SCHEMA:
            raise ValueError(f"unknown session_schema {how!r}; one of {list(self.SESSION_SCHEMA)}")
        return how

    def _instructions(self) -> Path | None:
        """`engine_params.instructions_file`: the file that replaces codex's
        base instructions, resolved against the checkout; None when unset."""
        raw = self.param("instructions_file", None)
        if not raw:
            return None
        path = Path(str(raw))
        path = path if path.is_absolute() else REPO_ROOT / path
        if not path.is_file():
            raise RuntimeError(f"engine_params.instructions_file does not exist: {path}")
        return path

    def _instructions_id(self) -> str | None:
        source = self._instructions()
        if source is None:
            return None
        import hashlib  # noqa: PLC0415

        return f"{source.name}@{hashlib.sha256(source.read_bytes()).hexdigest()[:10]}"

    def _overrides(self, web: bool, work: Path | None = None) -> list[str]:
        """The `-c` settings every codex call carries, `exec` and `resume` alike:
        the provider, the effort, the research-mode shell, web search, the
        key kept out of the agent's commands, and our instructions file when
        one is set (copied into `work`, where an isolated codex can read it)."""
        mode = self.param("mode", MODE_RESEARCH)
        web_search = web and mode == MODE_RESEARCH
        effort = self._effort(web_search)
        argv: list[str] = []
        source = self._instructions()
        if source is not None and work is not None:
            copy = work / ".codex" / "sheldon_instructions.md"
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
            argv += ["-c", f"model_instructions_file={json.dumps(str(copy))}"]
        for override in self.param("provider_config", None) or _provider_config():
            argv += ["-c", override]
        if effort:
            argv += ["-c", f"model_reasoning_effort={effort}"]
        if mode == MODE_RESEARCH:
            argv += [
                "-c",
                "sandbox_workspace_write.network_access=true",
                "-c",
                "shell_environment_policy.inherit=all",
            ]
        argv += ["-c", "tools.web_search=true"] if web_search else ["-c", WEB_SEARCH_OFF]
        # The key is codex's to call the model with, not its tool commands':
        # left alone, every command the agent runs has it in the environment.
        # `exclude` by itself does not remove it. Codex starts tool commands
        # from a snapshot of its login-shell environment taken at startup,
        # which carries the whole environment past the policy, so the snapshot
        # goes too. Codex reads `env_key` from its own process, and loses
        # nothing by either.
        argv += [
            "-c",
            "features.shell_snapshot=false",
            "-c",
            'shell_environment_policy.exclude=["OPENAI_API_KEY"]',
        ]
        return argv

    def _resume_argv(self, session_id: str, model: str | None, out: Path, *, web: bool = False,
                     work: Path | None = None) -> list[str]:
        """`codex exec resume <id> -`: the same settings as `_argv`, the sandbox
        mode as config (resume takes no `--sandbox`), no `--cd` (the process
        runs in the session's directory), no `--output-schema` (resume takes
        none; the shape is in the message)."""
        mode = self.param("mode", MODE_RESEARCH)
        argv = [self.param("binary", "codex"), "exec", "resume", *self._overrides(web, work)]
        if self.param("bypass_sandbox", False):
            argv += ["--dangerously-bypass-approvals-and-sandbox"]
        else:
            argv += ["-c", f'sandbox_mode="{"workspace-write" if mode == MODE_RESEARCH else "read-only"}"']
        argv += ["--skip-git-repo-check", "-m", model or self.param("model", "gpt-5.6-terra"),
                 "--output-last-message", str(out), session_id, "-"]
        return argv

    def _argv(
        self,
        task_dir: Path,
        work: Path,
        model: str | None,
        schema: dict | None,
        out: Path,
        mcp_url: str | None = None,
        loop: dict[str, Any] | None = None,
        web: bool = False,
    ) -> list[str]:
        """The codex command line. `web` is the run's `params.web_tools`:
        codex searches the web only in research mode on a run that allows it."""
        binary = self.param("binary", "codex")
        mode = self.param("mode", MODE_RESEARCH)

        argv = [binary, "exec", "--skip-git-repo-check", "--cd", str(work)]
        argv += self._overrides(web, work)
        # Codex `exec` denies every MCP tool call under all four approval
        # policies -- `never`, `on-request`, `untrusted`, `--full-auto` -- with
        # "user cancelled MCP tool call", and never sends the request. Verified
        # against a trivial stdio server too, so it is codex's gate rather than
        # anything about our bridge. The only setting that lets one through also
        # drops the filesystem sandbox, so serving probes to codex and sandboxing
        # codex are mutually exclusive in this version. Off by default: turning
        # it on is a decision about the machine the run is on, and `cwd` should
        # point somewhere disposable when it is.
        if self.param("bypass_sandbox", False):
            argv += ["--dangerously-bypass-approvals-and-sandbox"]
        elif mode == MODE_RESEARCH:
            argv += ["--sandbox", "workspace-write"]
        else:
            argv += ["--sandbox", "read-only"]

        if mcp_url:
            # The benchmark's probes, served live from this process. Without
            # this codex answers with its own shell against a toolbox nobody
            # else was offered, which is a different experiment. Note that codex
            # will not actually *call* them unless `bypass_sandbox` is set --
            # see above; the tools are offered and listed either way.
            name = self.param("mcp_name", "sheldon")
            argv += [
                "-c",
                f"mcp_servers.{name}.url={json.dumps(mcp_url)}",
                "-c",
                f"mcp_servers.{name}.startup_timeout_sec=30",
                "-c",
                # The same limit as the bridge and the shim: a fixed 300 s here
                # gave up on every evaluation that waited its turn behind
                # another (`eval_exclusive`) while the bridge was still waiting.
                f"mcp_servers.{name}.tool_timeout_sec={int(float(self.param('probe_timeout', SHIM_TIMEOUT)))}",
            ]

        if loop:
            # The Stop hook that runs the loop, and the role the falsify stage
            # may spawn. Session-flag config, so the user's ~/.codex is untouched
            # and the arm is reproducible from the run's config alone. TOML
            # strings, spelled with JSON quoting, which TOML accepts for these.
            command = f"{loop['python']} {loop['hook']}"
            argv += [
                "-c",
                "hooks.Stop=[{hooks=[{type=\"command\",command="
                f"{json.dumps(command)},timeout=180}}]}}]",
                "-c",
                f"agents.{loop['role_name']}.description="
                + json.dumps("Attacks exactly one hypothesis and reports a verdict."),
                "-c",
                f"agents.{loop['role_name']}.config_file={json.dumps(str(loop['role_file']))}",
            ]
        argv += ["-m", model or self.param("model", "gpt-5.6-terra"), "--color", "never"]
        if schema is not None:
            schema_file = task_dir / "schema.json"
            schema_file.write_text(json.dumps(schema), encoding="utf-8")
            argv += ["--output-schema", str(schema_file)]
        # `-` reads the prompt from stdin. Never pass it as an argv element:
        # a long prompt blows past the ~128KB argv limit.
        argv += ["--output-last-message", str(out), "-"]
        return argv

    def _describe(
        self, model: str | None, schema_name: str | None,
        sandbox: isolation.Sandbox | None, mcp_url: str | None, work: Path,
        *, web: bool = False,
    ) -> dict[str, Any]:
        """The settings `_argv` encodes, as fields for the trace."""
        mode = self.param("mode", MODE_RESEARCH)
        web_search = web and mode == MODE_RESEARCH
        if self.param("bypass_sandbox", False):
            codex_sandbox = "none (bypass)"
        elif mode == MODE_RESEARCH:
            codex_sandbox = "workspace-write"
        else:
            codex_sandbox = "read-only"
        return {
            "model": model or self.param("model", "gpt-5.6-terra"),
            "mode": mode,
            "reasoning": self._effort(web_search) or "default",
            "codex_sandbox": codex_sandbox,
            # The harness's sandbox around codex, and whether the commands
            # codex runs have the machine's network: never in reason mode, and
            # not under the network jail.
            "isolated": sandbox is not None,
            "network": mode == MODE_RESEARCH and (sandbox is None or sandbox.network),
            "web_search": web_search,
            "schema": schema_name,
            "probes_offered": bool(mcp_url),
            "work": str(work),
            # Our replacement for codex's base instructions, by name and
            # content hash; None when codex's own stand.
            "instructions": self._instructions_id(),
        }

    def _shim_for(self, probes: Any, url: str) -> str:
        """The workspace shim for this engine's probe timeout."""
        return _shim_source(url, probes, float(self.param("probe_timeout", SHIM_TIMEOUT)))

    def _sandbox(self, ctx: RunContext) -> isolation.Sandbox | None:
        """The sandbox this task declares, if any.

        Codex brings its own shell and is offered no probes, so the benchmark's
        isolation cannot reach it through a probe the way it reaches every other
        method. The runner puts `Benchmark.sandbox(task)` on the run context for
        exactly this; a probe that carries a declaration (a run with
        `offer_tools`) is merged in. `engine_params.isolate` with nothing
        declared is an error -- nothing says what to show.
        """
        specs = []
        if getattr(ctx, "sandbox", None) is not None:
            specs.append(ctx.sandbox)
        probes = ctx.tools.probes.values() if ctx.tools else ()
        specs += [p.sandbox for p in probes if getattr(p, "sandbox", None) is not None]
        if not specs:
            if self.param("isolate", False):
                raise RuntimeError(
                    "engine_params.isolate is set but the task declares no sandbox; "
                    "set the benchmark's isolate option"
                )
            return None
        merged = specs[0]
        for spec in specs[1:]:
            merged = merged.merged(spec)
        return merged

    def _isolate(
        self, argv: list[str], sandbox: isolation.Sandbox, work: Path, task_dir: Path,
        workspace: Path | None = None,
        *,
        prefix: list[str] | None = None,
        extra_writable: list[Path | None] | None = None,
        key: str | None = None,
    ) -> list[str]:
        """`argv` run inside `sandbox`, with what codex itself needs added.

        `prefix` is a command that runs codex inside the sandbox rather than
        codex itself -- the network jail's relay -- and `extra_writable` is
        what that command needs mounted (its socket directory). `key` is
        what codex is given as its API key in place of the real one: the
        jail's token, which only the jail's model proxy accepts.

        Codex's own sandbox writes only to its working directory and `/tmp`, so
        each declared writable path is also handed to it, as the config value
        `sandbox_workspace_write.writable_roots`, or the report the instruction
        asks for can never be written. Not with `--add-dir`: codex 0.128 lists
        such a folder as writable and then leaves it out of the sandbox it
        builds for the commands it runs, so a write there is refused unless
        the folder happens to sit under `/tmp`.

        It gets a codex home of its own inside the working directory: the
        user's `~/.codex` holds earlier sessions, answers included, and session
        rollouts written there would be invisible to `_rollouts_for` anyway.

        The task's `workspace` -- the directory the run's shell opens in, where
        a stage is told to write its artifact and the only place the evaluator
        will read one from -- is mounted writable too. It is the shell probe's
        cwd, not part of the benchmark's declaration, so it was not here: a
        builder moved onto codex wrote its candidate in codex's own directory,
        found "the stated workspace directory absent", tested with its own
        python and submitted unrun.
        """
        at = argv.index("--cd") + 2 if "--cd" in argv else argv.index("resume") + 1
        writable = [*sandbox.writable, *([str(workspace)] if workspace else [])]
        added = (
            ["-c", "sandbox_workspace_write.writable_roots=" + json.dumps(writable)]
            if writable else []
        )
        argv = [*argv[:at], *added, *argv[at:]]
        found = shutil.which(argv[0])
        extra_ro: list[str] = []
        if found:
            # The *resolved* path, not what `which` returned. `which` finds a
            # symlink on PATH, and following it inside the sandbox needs every
            # hop of the chain mounted -- here `~/.local/bin/codex` pointed at
            # `/nlp/scr/<user>/bin/codex`, itself a symlink into `/juice2/...`,
            # and only the two ends were mounted. bwrap reported the exec path
            # as "No such file or directory", which reads like a missing binary
            # rather than an unmounted middle hop. Exec the real file and the
            # chain does not have to exist in here at all.
            real = Path(found).resolve()
            argv = [str(real), *argv[1:]]
            if not str(real).startswith("/usr/"):
                extra_ro += [str(Path(found).parent), str(real.parent)]
        home = work / ".codex"
        home.mkdir(parents=True, exist_ok=True)
        env = {"HOME": str(work), "CODEX_HOME": str(home)}
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
            if os.environ.get(name):
                env[name] = os.environ[name]
        if key:
            env["OPENAI_API_KEY"] = key
        return sandbox.wrap(
            [*(prefix or []), *argv], chdir=work, env=env,
            extra_read_only=extra_ro,
            extra_writable=[work, task_dir, workspace, *(extra_writable or [])],
        )

    def _keep_transcript(
        self, ctx: RunContext, task_dir: Path, tag: str,
        work: Path | None = None, since: float = 0.0,
    ) -> None:
        """Save what codex actually did, beside the task's trace.

        Codex is the one engine whose steps we do not otherwise see: it decides
        for itself what to run, and `LLM._trace_call` never sees its calls
        because they do not go through our client. The transcript lived only in
        the `TemporaryDirectory`, so after a run there was no way to answer how
        it reached anything.

        Two files per call, named by round when the trace knows one
        (`<task>.codex.r2.explore.log`), so a later round does not overwrite
        an earlier one: the transcript, and codex's own session rollout --
        every command, output and token count, with timestamps. The rollout
        otherwise lives in the call's work directory, which is disposable. An
        `engine.transcript` event names both files.
        """
        if ctx.trace.path is None:
            return
        src = task_dir / "transcript.log"
        rnd = getattr(ctx.trace, "round", None)
        stem = f".codex.r{rnd}.{tag or 'run'}" if rnd is not None else f".codex.{tag or 'run'}"
        kept: dict[str, str] = {}
        try:
            if src.exists():
                dest = ctx.trace.path.with_suffix(f"{stem}.log")
                dest.write_text(src.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
                kept["log"] = dest.name
            rollouts = _rollouts_for(work, since) if work is not None else []
            if rollouts:
                dest = ctx.trace.path.with_suffix(f"{stem}.rollout.jsonl")
                with open(dest, "w", encoding="utf-8") as out:
                    for path in rollouts:
                        out.write(path.read_text(encoding="utf-8", errors="replace"))
                        out.write("\n")
                kept["rollout"] = dest.name
        except OSError as e:  # noqa: BLE001 - a lost transcript is not a failed run
            ctx.trace.log("engine.transcript_failed", error=str(e))
            return
        if kept:
            ctx.trace.log("engine.transcript", engine=self.name, tag=tag, **kept)

    def _usd_cap(self, ctx: RunContext) -> float | None:
        """What this call may spend: the task budget's remainder, if watching."""
        if not self.param("usd_watchdog", False):
            return None
        limit = getattr(ctx.budget, "max_usd", None)
        if limit is None:
            return None
        return max(0.0, float(limit) - float(ctx.budget.spent.cost_usd))

    def _spend_so_far(self, work: Path, since: float, before: tuple[int, int, int] = (0, 0, 0)) -> float:
        """Dollars this call has used so far, read from its rollouts. `before`
        is a resumed session's totals when the call began: its rollout counts
        from the session's start."""
        inp, out, cached = _less(_tokens_for_workspace(work, 0.0 if any(before) else since), before)
        return codex_cost(inp, out, cached, self.param("rates", DEFAULT_RATES))

    async def _spawn(
        self,
        argv: list[str],
        prompt_file: Path,
        task_dir: Path,
        work: Path,
        usd_cap: float | None = None,
        since: float = 0.0,
        timeout: float | None = None,
        extra_env: dict[str, str] | None = None,
        before: tuple[int, int, int] = (0, 0, 0),
    ) -> tuple[int, str]:
        env = os.environ.copy()
        env.pop("VIRTUAL_ENV", None)  # or Codex inherits this repo's venv
        env.update(extra_env or {})
        transcript = task_dir / "transcript.log"
        timeout = float(timeout or self.param("timeout", 1800))
        poll = float(self.param("usd_poll", 10.0))
        with open(prompt_file, "rb") as stdin, open(transcript, "wb") as log:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=stdin,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(work),
                env=env,
                start_new_session=True,
            )
            deadline = time.time() + timeout
            try:
                while True:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        raise TimeoutError
                    wait = remaining if usd_cap is None else min(poll, remaining)
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=wait)
                        break
                    except TimeoutError:
                        if usd_cap is None:
                            raise
                        # The rollout is written as codex goes, so the spend
                        # is readable mid-flight; a poll is a sampler, not a
                        # limiter, and can overshoot by one poll's worth.
                        spent = self._spend_so_far(work, since, before)
                        if spent >= usd_cap:
                            _kill_group(proc)
                            await proc.wait()
                            return (
                                BUDGET_EXIT,
                                f"usd cap ${usd_cap:.2f} reached (${spent:.2f} observed)",
                            )
            except TimeoutError:
                _kill_group(proc)
                await proc.wait()
                return TIMEOUT_EXIT, f"timeout after {timeout}s"
        tail = transcript.read_text(encoding="utf-8", errors="replace")[-2000:]
        return proc.returncode or 0, tail

    # -- cost --------------------------------------------------------------

    def _recover_usage(self, work: Path, since: float, task_dir: Path,
                       before: tuple[int, int, int] = (0, 0, 0)) -> Usage:
        """Read real spend back out of Codex's own session rollout.

        Codex bills against its own credentials, so `LLM.complete` never sees
        these calls. Without this the cost column would silently read zero for
        a Codex run, which is worse than an approximate number.
        """
        usage = Usage(calls=1)
        # Every rollout whose cwd is this workspace, not only the newest: a
        # spawned falsifier is its own rollout in the same cwd, and taking the
        # latest file alone either dropped the parent or dropped the child --
        # both real spend, and under `codex-loop` the child can cost more.
        usage.input_tokens, usage.output_tokens, usage.cache_read_tokens = _less(
            _tokens_for_workspace(work, 0.0 if any(before) else since), before
        )
        if not (usage.input_tokens or usage.output_tokens):
            transcript = task_dir / "transcript.log"
            if transcript.exists():
                match = _TOKENS_RE.search(transcript.read_text(encoding="utf-8", errors="replace"))
                if match:
                    usage.output_tokens = int(match.group(1).replace(",", ""))
        usage.cost_usd = codex_cost(usage.input_tokens, usage.output_tokens, usage.cache_read_tokens,
                                    self.param("rates", DEFAULT_RATES))
        return usage

    def check(self) -> list[str]:
        binary = self.param("binary", "codex")
        if shutil.which(binary) is None:
            return [f"{binary!r} not found on PATH"]
        return []


# -- helpers ---------------------------------------------------------------

#: $ per million tokens (input, output) when `engine_params.rates` is unset:
#: gpt-5.6-terra at the proxy's prices (sheldon/core/llm.py `PRICING`).
DEFAULT_RATES = (2.00, 12.00)


def codex_cost(uncached: int, output: int, cached: int, rates: Any) -> float:
    """What codex's tokens cost at `rates`, priced the way the proxy prices them.

    Cached input bills at 0.1x the input rate. Uncached input bills at the
    cache-write rate, 1.25x: every codex request is far longer than the
    proxy's cache threshold, so the uncached part of each one is written to
    the cache (on terra a 4k-token prompt's uncached tokens were all billed as
    writes). Leaving cached input out entirely, as this used to, priced
    two-thirds of codex's spend at zero on ORCA-Bench (hdo2: 226M cached
    tokens against 20M uncached)."""
    rate_in, rate_out = (float(x) for x in rates)
    return (uncached * rate_in * 1.25 + cached * rate_in * 0.1 + output * rate_out) / 1_000_000


#: Written into codex's workspace when `probe_transport` includes "python".
_SHIM = """\"\"\"The harness's probes, callable from this workspace.

Each function forwards to the running sheldon process and returns the probe's
result as text. They are the same probe objects every other method is offered —
the same per-task budgets, the same recorded retrievals — so a call here counts
exactly as it would anywhere else.

    python3 sheldon_probes.py <name> '<json arguments>'
\"\"\"

import json
import sys
import urllib.request

URL = {url!r}
TIMEOUT = {timeout!r}


def call(name, **arguments):
    \"\"\"Invoke a probe by name. Returns its result as a string.\"\"\"
    request = {{
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {{"name": name, "arguments": arguments}},
    }}
    body = json.dumps(request).encode()
    headers = {{"Content-Type": "application/json", "Accept": "application/json"}}
    with urllib.request.urlopen(
        urllib.request.Request(URL, data=body, headers=headers), timeout=TIMEOUT
    ) as response:
        payload = json.load(response)
    if "error" in payload:
        return "probe error: " + json.dumps(payload["error"])
    content = (payload.get("result") or {{}}).get("content") or []
    return "\\n".join(part.get("text", "") for part in content)


{functions}

if __name__ == "__main__":
    name = sys.argv[1]
    arguments = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {{}}
    print(call(name, **arguments))
"""


def _shim_source(url: str, probes: Any, timeout: float = SHIM_TIMEOUT) -> str:
    """The workspace module, with one wrapper per probe.

    `timeout` is how long a shim call waits on the bridge. It has to exceed the
    slowest probe or the agent is billed for work it never sees: a probe that
    outlasts the wait runs, is recorded, charges the budget and comes back to
    codex as `timed out` -- so a working artifact can be retried as a crash.
    """
    functions = []
    for name in sorted(probes.probes):
        probe = probes.probes[name]
        schema = probe.input_schema or {}
        fields = list((schema.get("properties") or {}).keys())
        params = ", ".join(f"{f}=None" for f in fields)
        passed = ", ".join(f"{f}={f}" for f in fields)
        doc = " ".join((probe.description or "").split())[:400]
        body = (
            f"def {name}({params}):\n"
            f'    """{doc}"""\n'
            f"    arguments = {{k: v for k, v in dict({passed}).items() if v is not None}}\n"
            f'    return call("{name}", **arguments)\n'
        )
        functions.append(body)
    return _SHIM.format(url=url, timeout=float(timeout), functions="\n".join(functions))


def _shim_prompt(probes: Any) -> str:
    """What the prompt has to say for the shim to be usable.

    Codex is not handed tool definitions the way a native tool loop is, so the
    signatures have to arrive as text or the file may as well not be there.
    """
    lines = [
        "## Tools available in this workspace",
        "",
        "`sheldon_probes.py` is already written in your working directory. It exposes the",
        "investigation tools for this task. Import it and call the functions -- this is",
        "the only way to reach the task's data, and answering without it means answering",
        "without evidence.",
        "",
        "```python",
        "import sheldon_probes",
        "print(sheldon_probes.NAME(arg=...))",
        "```",
        "",
        "Only calls made through `sheldon_probes` are on the record. A command you run in",
        "this shell is invisible to the investigation: an artifact you test only here is",
        "recorded as never run, and is sent back. Whatever the task must see you run --",
        "the artifact you submit, the check that measures it -- run it through these",
        "tools, by its file path where a tool takes one.",
        "",
    ]
    for name in sorted(probes.probes):
        probe = probes.probes[name]
        schema = probe.input_schema or {}
        properties = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        args = ", ".join(f"{f}" + ("" if f in required else "=None") for f in properties)
        lines.append(f"- `{name}({args})` -- {' '.join((probe.description or '').split())[:220]}")
    return "\n".join(lines)


def _budget_prompt(cap: float, urge: bool = True) -> str:
    """Tell codex its spend limit, so pacing is a decision rather than a surprise.
    `spend_urge: false` (an engine param) drops the closing instruction to keep
    working until the limit; the default keeps it, so earlier runs reproduce."""
    text = (
        "## Spend limit\n\n"
        f"About ${cap:.2f} of model usage remains for this task. The harness stops "
        "this session when it is spent; stopping earlier forfeits the remainder"
    )
    return text + (", so keep working until it does." if urge else ".")


_BASE_URL_ARG = re.compile(r'^(model_providers\.[\w-]+\.base_url)="(.*)"$')


def _model_endpoint(argv: list[str]) -> str:
    """The model endpoint this codex command line names. A jailed codex can
    reach only what is carried in, so the endpoint has to be known here:
    codex's built-in provider, which names none, cannot be used in the jail."""
    for a in argv:
        m = _BASE_URL_ARG.match(a)
        if m:
            return m.group(2)
    raise RuntimeError(
        "codex under the network jail needs its model endpoint on the command line: "
        "set OPENAI_BASE_URL (or a `model_providers.<name>.base_url` in "
        "engine_params.provider_config), or run with `network_jail: false`"
    )


def _through_proxy(argv: list[str], model_base_url: str | None) -> list[str]:
    """`argv` with codex's provider pointed at the jail's model proxy."""
    if not model_base_url:
        return list(argv)
    return [_BASE_URL_ARG.sub(lambda m: f'{m.group(1)}="{model_base_url}"', a) for a in argv]


def _provider_config() -> list[str]:
    """Point Codex at the same endpoint the rest of the harness uses.

    Without this, Codex would quietly run against whatever provider its own
    `~/.codex/config.toml` names — a different model, a different bill, and a
    comparison that no longer means what the run label says. Override wholesale
    with `engine_params.provider_config`.
    """
    base = os.environ.get("OPENAI_BASE_URL")
    if not base:
        return []
    from sheldon.core.llm import normalize_base_url  # noqa: PLC0415

    return [
        "model_provider=sheldon",
        'model_providers.sheldon.name="sheldon endpoint"',
        f'model_providers.sheldon.base_url="{normalize_base_url(base)}"',
        'model_providers.sheldon.env_key="OPENAI_API_KEY"',
        'model_providers.sheldon.wire_api="responses"',
    ]


def _terminal_schema(
    extra_tools: list[dict[str, Any]] | None, stop_on: set[str] | None
) -> tuple[dict | None, str | None]:
    """If the caller wants one specific tool called, use its schema as the
    output schema — the closest Codex can get to calling it."""
    if not stop_on or not extra_tools:
        return None, None
    for tool in extra_tools:
        if tool.get("name") in stop_on and tool.get("input_schema"):
            return _strict(tool["input_schema"]), tool["name"]
    return None, None


def _strict(schema: Any) -> Any:
    """Stamp `additionalProperties: false` on every object in the schema.

    `--output-schema` is enforced as a strict response format, and a strict
    provider rejects any object that does not say so — including the ones inside
    `$defs`, which is where a nested pydantic model ends up. Our schemas come
    from `model_json_schema()`, which never emits the key, so every structured
    Codex call failed the request outright:

        Invalid schema for response_format 'codex_output_schema':
        In context=(), 'additionalProperties' is required to be supplied and to
        be false.

    That is a 400 before any work happens, so the engine burned its whole
    timeout retrying and reported nothing. Copied rather than mutated: the tool
    definition is shared with the other engines, which do not want this.

    Strict mode has a second requirement with the same shape, and every `sheldon`
    stage tripped it: `required` must name *every* key in `properties`. Our
    schemas come from pydantic models whose optional fields carry defaults, so
    `model_json_schema()` leaves them out of `required` and the provider rejects
    the request:

        Invalid schema for response_format 'codex_output_schema':
        'required' is required to be supplied and to be an array including
        every key in properties. Missing 'rationale'.

    Assigned rather than defaulted, because the failing case is a `required`
    list that already exists and is merely incomplete. A field the model has
    nothing to say about comes back empty rather than absent, which is what the
    pydantic default would have produced anyway.
    """
    if isinstance(schema, list):
        return [_strict(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: _strict(v) for k, v in schema.items()}
    if out.get("type") == "object" or "properties" in out:
        out.setdefault("additionalProperties", False)
        properties = out.get("properties")
        if isinstance(properties, dict) and properties:
            out["required"] = list(properties)
    return out


def _kill_group(proc: Any) -> None:
    import signal  # noqa: PLC0415

    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, OSError):
        pass


def _task_workspace(ctx: RunContext) -> Path | None:
    """The directory the run's shell opens in, read off the probes the way the
    method layer does: a probe that takes a path carries it as `workspace`, a
    shell as `cwd`. None where the run has no such directory."""
    tools = getattr(ctx, "tools", None)
    for probe in (tools.probes.values() if tools else ()):
        where = getattr(probe, "workspace", None) or getattr(probe, "cwd", None)
        if where:
            return Path(str(where))
    return None


def _session_cwd(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            event = json.loads(f.readline())
        if event.get("type") == "session_meta":
            return (event.get("payload") or {}).get("cwd")
    except (OSError, ValueError):
        return None
    return None


def _less(totals: tuple[int, int, int], before: tuple[int, int, int]) -> tuple[int, int, int]:
    """Token totals minus a resumed session's totals at the start of the call."""
    return tuple(max(0, int(a) - int(b)) for a, b in zip(totals, before, strict=True))  # type: ignore[return-value]


def _session_id(rollout: Path) -> str | None:
    """A codex session's id: the first record of its rollout is its metadata."""
    try:
        with open(rollout, encoding="utf-8") as f:
            first = json.loads(f.readline() or "{}")
    except (OSError, ValueError):
        return None
    sid = (first.get("payload") or {}).get("id")
    return str(sid) if sid else None


def _shape_prompt(schema: dict) -> str:
    """The answer's shape, said in the message, for a call that cannot pass
    `--output-schema` (a resumed session)."""
    return ("## Answer format\n\nEnd with your final message as one JSON object that matches this "
            "schema, and nothing else in that message:\n\n```json\n" + json.dumps(schema) + "\n```")


def _unfence(text: str) -> str:
    """The JSON in a reply that may wrap it in a code fence or a line of prose."""
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        return m.group(1)
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if 0 <= start < end else text


def _rollouts_for(work: Path, since: float) -> list[Path]:
    """Every Codex session since `since` whose cwd is our working directory.

    An isolated call has a codex home of its own inside the workspace, and its
    rollouts are there; otherwise they are in the user's `~/.codex`."""
    local = work / ".codex" / "sessions"
    root = local if local.is_dir() else Path(os.path.expanduser("~/.codex/sessions"))
    pattern = str(root / "**" / "rollout-*.jsonl")
    ours = [
        f
        for f in glob.glob(pattern, recursive=True)
        if os.path.getmtime(f) >= since and (cwd := _session_cwd(f)) and Path(cwd).resolve() == work
    ]
    return [Path(f) for f in sorted(ours, key=os.path.getmtime)]


def _latest_rollout(work: Path, since: float) -> Path | None:
    """The most recent Codex session whose cwd is our working directory."""
    ours = _rollouts_for(work, since)
    return ours[-1] if ours else None


def _tokens_for_workspace(work: Path, since: float) -> tuple[int, int, int]:
    """(uncached input, output, cached input) summed over the workspace's sessions."""
    inp = out = cached = 0
    for rollout in _rollouts_for(work, since):
        tokens = _tokens_from_rollout(rollout)
        if tokens:
            inp += tokens[0]
            out += tokens[1]
            cached += tokens[2]
    return inp, out, cached


def _tokens_from_rollout(path: Path) -> tuple[int, int, int] | None:
    """(uncached input, output, cached input). total_token_usage is cumulative,
    so the last one wins."""
    result = None
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"token_count"' not in line:
                    continue
                try:
                    info = (json.loads(line).get("payload") or {}).get("info") or {}
                except ValueError:
                    continue
                totals = info.get("total_token_usage")
                if isinstance(totals, dict):
                    cached = totals.get("cached_input_tokens", 0) or 0
                    inp = max(0, (totals.get("input_tokens", 0) or 0) - cached)
                    out = totals.get("output_tokens", 0) or 0
                    if inp + out > 0:
                        result = (inp, out, cached)
    except OSError:
        return None
    return result
