"""`round_in_codex: true`: a round's candidate analysis, comparative analysis
and exploit as one codex conversation.

The batched candidate analysis opens a codex session named for the round
(`ctx.scratch["codex_session"]`, which the codex engine reads); comparative
analysis and exploit are then sent into that session as user messages, so the
agent that weighs the hypotheses against each other and decides what happens
to each is the one that just ran every query and saw every result -- not a
reader of the observations filed from them. The messages are the staged
prompts, which carry the task, the hypotheses and the observations in full, so
a resume that fails can be made again as a fresh call. Explore and select are
unchanged, and the harness still files and applies every answer.

`round_in_codex: all` moves the rest of the round into the session too: the
region merge when a map is full, explore and select open it, so the agent that
proposes and picks the hypotheses is the one that then tests and judges them.
The plan and the final report stay where they were. `true` is `analysis`.

With `plan: false` there is no plan call, and the session's explore message is
the task statement as the benchmark gives it, marked as the original task,
then how it will be worked on -- in steps, not answered directly, and with no
final answer written until a step asks -- then the explore instructions
(`question_first`).

`codex_session_scope: task` keeps one session across the task's rounds instead
of one per round (`round`, the default): the registry of sessions outlives the
round, so a fixed name is all it takes.

Requires `candidate_analysis_batch` and `candidate_analysis_engine: codex`: one
codex call per iteration is what makes a single conversation per round, and
the session lives in codex."""

from __future__ import annotations

from dataclasses import replace

from sheldon.core.types import Usage
from sheldon.methods.sheldon import candidate_analysis, stages
from sheldon.methods.sheldon.candidate_analysis import batched
from sheldon.methods.sheldon.run import Run, staged
from sheldon.methods.sheldon.state import PENDING

KEY = "codex_session"


MODES = {False: "", None: "", "": "", True: "analysis", "analysis": "analysis", "all": "all"}
SCOPES = ("round", "task")


def mode(run: Run) -> str:
    """`""` (off), `analysis` (candidate analysis onward) or `all` (the whole
    round); refused where it cannot run."""
    raw = run.param("round_in_codex", False)
    if raw not in MODES:
        raise ValueError(f"round_in_codex must be true, false, analysis or all, not {raw!r}")
    how = MODES[raw]
    if how and not (batched(run) and run.param("candidate_analysis_engine", None) == "codex"):
        raise ValueError("round_in_codex needs candidate_analysis_batch: true and "
                         "candidate_analysis_engine: codex")
    if how == "all" and not stages.explore_looks(run):
        raise ValueError("round_in_codex: all cannot run explore without tools: codex brings its own shell")
    if str(run.param("codex_session_scope", "round")) not in SCOPES:
        raise ValueError(f"codex_session_scope must be one of {SCOPES}")
    return how


def enabled(run: Run) -> bool:
    """Whether any of the round runs in codex."""
    return bool(mode(run))


def whole_round(run: Run) -> bool:
    return mode(run) == "all"


def open_session(run: Run) -> None:
    """Name the codex session; the next codex call starts it, or resumes it
    when this task already has it (`codex_session_scope: task`)."""
    task = str(run.param("codex_session_scope", "round")) == "task"
    run.ctx.scratch[KEY] = "task" if task else f"r{run.round}"


def continuing(run: Run) -> bool:
    """Whether the named session already exists, so the next call resumes it."""
    sessions = run.ctx.scratch.get("codex_sessions") or {}
    return run.ctx.scratch.get(KEY) in sessions


def close_session(run: Run) -> None:
    run.ctx.scratch.pop(KEY, None)


async def comparative_and_exploit(run: Run) -> Usage:
    """Comparative analysis, then exploit, as messages in the round's session.
    Tagged under `candidate_analysis` so they run on its engine, with its
    settings, in its session."""
    usage = Usage()
    if stages.comparative_analysis_enabled(run):
        step = stages.comparative_analysis_step(run)
        step = replace(step, tag="candidate_analysis.comparative",
                       context={**step.context, "in_session": True})
        asked = await staged(run, step)
        usage += asked.usage
        stages.apply_comparative_analysis(run, asked.parsed, asked.retrievals)
    else:
        run.ctx.trace.log("comparative_analysis.skipped", round=run.round)
    step = stages.exploit_step(run)
    step = replace(step, tag="candidate_analysis.exploit", context={**step.context, "in_session": True})
    asked = await staged(run, step)
    usage += asked.usage
    stages.apply_exploit(run, asked.parsed)
    return usage


async def run_round(run: Run, chosen: list[str]) -> Usage:
    """Candidate analysis, comparative analysis and exploit in the round's
    codex session; the session's name is cleared whatever happens."""
    open_session(run)
    try:
        usage = await candidate_analysis.run_all(run, chosen)
        usage += await comparative_and_exploit(run)
    finally:
        close_session(run)
    return usage


def _in_session(run: Run, step, name: str):
    """A stage's call routed into the session: the candidate-analysis engine
    and settings, and the line saying it continues the conversation when it
    does."""
    return replace(step, tag=f"candidate_analysis.{name}",
                   context={**step.context, "in_session": continuing(run)})


async def run_whole_round(run: Run) -> tuple[Usage, bool]:
    """The round in the session (`round_in_codex: all`): merge if a map is
    full, explore, select, then the candidate analyses, comparative analysis
    and exploit. Returns what `round_*` returns: the spend and whether
    anything was tested."""
    open_session(run)
    try:
        usage = Usage()
        for spaces in ([stages.merge_needed(run)] if stages.merge_needed(run) else []):
            asked = await staged(run, _in_session(run, stages.merge_step(run, spaces), "merge"))
            usage += asked.usage
            stages.apply_merge(run, asked.parsed, spaces)
        step = _in_session(run, stages.explore_step(run), "explore")
        # The session that explores is the one that tests next, and says so.
        step = replace(step, context={**step.context, "same_agent": True,
                                      "question_first": not run.param("plan", True)})
        asked = await staged(run, step)
        usage += asked.usage
        stages.apply_explore(run, asked.parsed, asked.retrievals)
        if stages.select_needed(run):
            asked = await staged(run, _in_session(run, stages.select_step(run), "select"))
            usage += asked.usage
            chosen = stages.apply_select(run, asked.parsed)
        else:
            chosen = [h.id for h in run.state.of(PENDING)]
        chosen = chosen or stages.resumed_targets(run)
        if not chosen:
            return usage, False
        usage += await candidate_analysis.run_all(run, chosen)
        usage += await comparative_and_exploit(run)
        return usage, True
    finally:
        close_session(run)
