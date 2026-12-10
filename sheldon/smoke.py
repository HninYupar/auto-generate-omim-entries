"""End-to-end offline smoke test.

Builds three synthetic grid tasks on disk, runs the full `sheldon` loop
against a scripted `FakeLLM`, and asserts the pipeline solved them. No API key,
no network, a few seconds. Run it before every real run -- a wiring bug caught
here is free, and the same bug caught in a live sweep is not.

The script drives every stage the loop has, not only the happy path. The
scripted model opens with two wrong hypotheses. The local loop builds each one
as a file, runs it on the demonstrations, and files what it showed. Revise
shelves one and refines the other into the right rule; round 2 tests the
refinement; round 3 has nothing new to test, so the loop stops on its own rule
rather than the round cap; finalize submits the best artifact's path, which is
realized into the answer. Both modes run it.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from sheldon.benchmarks.base import Benchmark
from sheldon.core.config import Config
from sheldon.core.llm import FakeLLM
from sheldon.core.probes import Probe
from sheldon.core.registry import benchmarks
from sheldon.core.sandbox import run_transform
from sheldon.core.types import Falsification, Prediction, RunContext, Score, Task, Verifier
from sheldon.methods.sheldon.schemas import (
    EXPLORE_NO_HYPOTHESIS_REGIONS,
    SUBMIT_SCHEMAS,
    EvidenceOut,
    EvidenceOutNoRegion,
    ExploreOut,
    ExploreOutNoObs,
    ExploreOutNoObsSeeing,
    ExploreOutSeeing,
    FinalOut,
    HypothesisDraft,
    LocalBatchOut,
    LocalBatchOutNoRegion,
    LocalOut,
    LocalOutNoRegion,
    LocalResult,
    MergeDraft,
    MergeOut,
    ObservationDraft,
    PlanOut,
    RegionDraft,
    ReviseOp,
    ReviseOut,
    ReviseOutSplit,
    SelectOut,
    VerdictDraft,
)
from sheldon.runner import run_experiment

# The hidden rule the synthetic tasks follow, and the program that implements it.
PROGRAM = "def transform(grid):\n    return grid[::-1]\n"
REVISED_STATEMENT = "Rows are reversed top to bottom."
#: What the scripted model opens with: two wrong accounts, so the smoke drives a
#: real test -> revise cycle rather than only the happy path.
WRONG_PROGRAM = "def transform(grid):\n    return grid\n"
WRONG_STATEMENT = "The grid is returned unchanged."
#: Wrong along the other axis: mirrored, but left-to-right. Refining it into
#: the right rule is a genuine repair, not a reword.
MIRROR_PROGRAM = "def transform(grid):\n    return [row[::-1] for row in grid]\n"
MIRROR_STATEMENT = "Each row is reversed left to right."
PROGRAMS = {
    WRONG_STATEMENT: WRONG_PROGRAM,
    MIRROR_STATEMENT: MIRROR_PROGRAM,
    REVISED_STATEMENT: PROGRAM,
}
_PAIRS = [
    ([[1, 2], [3, 4]], [[3, 4], [1, 2]]),
    ([[5, 6], [7, 8]], [[7, 8], [5, 6]]),
    ([[1, 0], [0, 1]], [[0, 1], [1, 0]]),
    ([[9, 9], [1, 2]], [[1, 2], [9, 9]]),
]


#: The test-only benchmark the smoke runs on: a puzzle is a few input/output
#: grid pairs and a test input, the answer is the test output grid, and a
#: candidate is a Python `transform(grid)` run against the pairs. Small enough
#: to solve offline with a scripted model, and real enough to drive every stage.
BENCHMARK = "smoke-grid"

Grid = list[list[int]]


def _is_grid(obj: Any) -> bool:
    return (isinstance(obj, list) and bool(obj)
            and all(isinstance(r, list) and r and all(isinstance(c, int) for c in r) for r in obj))


def render_grid(grid: Grid) -> str:
    return "\n".join("".join(str(c) for c in row) for row in grid)


def parse_grid(text: str) -> Grid | None:
    """A JSON array of arrays in the text, or a run of equal-length digit lines."""
    for match in re.finditer(r"\[\s*\[.*?\]\s*\]", text, re.DOTALL):
        try:
            grid = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if _is_grid(grid):
            return grid
    rows = [[int(c) for c in ln.strip()] for ln in text.splitlines() if ln.strip().isdigit()]
    return rows if rows and len({len(r) for r in rows}) == 1 else None


class GridVerifier:
    """Runs a candidate `transform` against the demonstration pairs."""

    def __init__(self, task: Task, allow_code_exec: bool = True, timeout: float = 10.0) -> None:
        self.pairs = task.payload["train"]
        self.allow_code_exec = allow_code_exec
        self.timeout = timeout

    async def check(self, candidate: Any) -> Falsification:
        program = candidate.get("program") if isinstance(candidate, dict) else None
        if not program or not self.allow_code_exec:
            return Falsification(refuted=False, detail="no executable candidate")
        inputs = [p["input"] for p in self.pairs]
        res = run_transform(program, inputs, entry="transform", timeout=self.timeout)
        if not res.get("ok"):
            return Falsification(refuted=True, checked=0,
                                 counterexamples=[{"kind": "program_error", "error": res.get("error", "")}],
                                 detail=f"program failed to run: {res.get('error', '')}")
        bad = [{"kind": "mismatch", "pair": r["i"]} for r in res["results"]
               if not r["ok"] or r["value"] != self.pairs[r["i"]]["output"]]
        n = len(self.pairs)
        return Falsification(refuted=bool(bad), counterexamples=bad, checked=n,
                             detail=f"{n - len(bad)}/{n} demonstration pairs reproduced")


@benchmarks.register(BENCHMARK)
class SmokeGrid(Benchmark):
    name = BENCHMARK
    blurb = "synthetic grid puzzles for the offline smoke test"
    splits = ("train", "eval")
    answer_kind = "grid"
    answer_format = (
        "Give the output grid as rows of digits, one row per line. Or give a "
        "```python``` block defining `transform(grid) -> grid` and it will be run "
        "on the test input for you."
    )
    executable_candidates = True
    candidate_contract = (
        "Python source defining `transform(grid) -> grid`, executed against every "
        "demonstration pair, so it must run as written with no placeholders"
    )

    def load(self, split: str = "eval", limit: int | None = None, seed: int = 0) -> list[Task]:
        d = self.root / {"train": "training"}.get(split, "evaluation")
        tasks = []
        for path in sorted(d.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            demos, test = raw["train"], raw["test"][0]
            parts = ["You are given input/output grid pairs that all follow one hidden rule.", ""]
            for i, pair in enumerate(demos, 1):
                parts += [f"## Example {i}", "Input:", render_grid(pair["input"]),
                          "Output:", render_grid(pair["output"]), ""]
            parts += ["## Test", "Input:", render_grid(test["input"]), ""]
            tasks.append(Task(id=path.stem, benchmark=self.name, question="\n".join(parts),
                              payload={"train": demos, "test_input": test["input"]},
                              answer=test.get("output"), meta={"file": path.name}))
        return self.subsample(tasks, limit, seed)

    def parse_answer(self, text: str) -> Any:
        return parse_grid(text)

    def verifier(self, task: Task) -> Verifier | None:
        return GridVerifier(task, allow_code_exec=bool(self.opts.get("sandbox", True)))

    def python_context(self, task: Task) -> dict[str, Any]:
        return {"demos": task.payload["train"], "test_input": task.payload["test_input"]}

    def probes(self, task: Task) -> list[Probe]:
        return [*super().probes(task), *self.oracle_probes(task)]

    def realize(self, task: Task, candidate: dict[str, Any]) -> Any:
        program = candidate.get("program") if isinstance(candidate, dict) else None
        if not program or not self.opts.get("sandbox", True):
            return None
        res = run_transform(program, [task.payload["test_input"]], entry="transform", timeout=10.0)
        first = (res.get("results") or [{}])[0] if res.get("ok") else {}
        return first["value"] if first.get("ok") and _is_grid(first.get("value")) else None

    async def score(self, task: Task, pred: Prediction, ctx: RunContext) -> Score:
        answer = (pred.attempts or [pred.answer])[0]
        return Score(task_id=task.id, score=float(answer == task.answer),
                     metrics={"parsed": float(_is_grid(answer))})


def write_synthetic_tasks(root: Path) -> Path:
    """Three tasks whose rule is 'reverse the row order'."""
    d = root / BENCHMARK / "evaluation"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        demos = [{"input": a, "output": b} for a, b in _PAIRS[: 3 + (i % 2)]]
        # three rows, so a test grid can never coincide with a two-row demo pair
        test_in = [[i + 1, i + 2], [i + 3, i + 4], [i + 5, i + 6]]
        payload = {
            "train": demos,
            "test": [{"input": test_in, "output": test_in[::-1]}],
        }
        (d / f"synthetic_{i}.json").write_text(json.dumps(payload), encoding="utf-8")
    return root / BENCHMARK


_HYP = re.compile(r"^- \[(h\d+)\] (.+?)  \((pending|tested|shelved)", re.M)
_LOCAL = re.compile(r"^LOCAL (h\d+) (\S+): reproduces (\d+) of (\d+)", re.M)
_ARTIFACT = re.compile(r"^  - artifact: (\S+)$", re.M)
_STATEMENT = re.compile(r"^---\n(.*?)\n---$", re.M | re.S)
_DECIDE = re.compile(r"Decide every one of: (.+?)\.$", re.M)
#: A session turn names hypotheses by id and does not repeat what the
#: conversation already holds; a real model remembers, this one keeps a table.
#: Every task in the smoke opens the same way, so ids mean the same claim.
_SEEN: dict[str, str] = {}


def _path(hid: str, tag: str) -> str:
    return str(Path(tempfile.gettempdir()) / f"sheldon-hd-smoke-{tag}-{hid}.py")


def _snippet(hid: str, statement: str, path: str) -> str:
    program = PROGRAMS[statement]
    return "\n".join([
        f"open({path!r}, 'w').write({program!r})",
        "ns = {}",
        f"exec(open({path!r}).read(), ns)",
        "ok = [ns['transform'](d['input']) == d['output'] for d in demos]",
        f"print('LOCAL {hid} {path}: reproduces %d of %d' % (sum(ok), len(ok)))",
    ])


#: The shapes `observation_regions: false` asks for, and the full shape each is
#: answered from: the same answer, its region fields dropped on the way in.
_NO_REGION = {ExploreOutNoObs: ExploreOut, LocalOutNoRegion: LocalOut, EvidenceOutNoRegion: EvidenceOut,
              LocalBatchOutNoRegion: LocalBatchOut,
              # `explore_observations` and `exploit_split`: the same answers, in
              # the wider shapes those switches ask for
              ExploreOutSeeing: ExploreOut, ExploreOutNoObsSeeing: ExploreOut, ReviseOutSplit: ReviseOut,
              # `hypothesis_regions: false`: explore's answer with no hypothesis map
              **{model: ExploreOut for model, _tool in EXPLORE_NO_HYPOTHESIS_REGIONS.values()}}


def _under_test(prompt: str) -> list[tuple[str, str]]:
    """The (id, statement) pairs a batched local test lists, in order."""
    section = prompt.split("**Hypotheses under test**", 1)[-1].split("**Observation regions**", 1)[0]
    return [(h, s) for h, s, _st in _HYP.findall(section) if s in PROGRAMS]


def scripted(prompt: str, schema: Any) -> Any:
    if schema in _NO_REGION:
        return schema.model_validate(scripted(prompt, _NO_REGION[schema]).model_dump())
    _SEEN.update({hid: st for hid, st, _s in _HYP.findall(prompt)})
    if schema is PlanOut:
        m = _STATEMENT.search(prompt)
        return PlanOut(situation=m.group(1) if m else "")
    if schema is MergeOut:
        return MergeOut(merges=[MergeDraft(space="h", members=["flip", "identity"], name="symmetry",
                                           axis="geometry", description="any reflection or none",
                                           why="one of them reproduces no pair")])
    if schema is ExploreOut:
        if "**Current hypotheses**" in prompt:
            return ExploreOut()
        return ExploreOut(
            hypothesis_regions=[RegionDraft(axis="geometry", name="flip", description="a reflection"),
                                RegionDraft(axis="geometry", name="identity", description="no change")],
            observation_regions=[RegionDraft(axis="evidence", name="candidate runs",
                                             description="a candidate run on the given pairs")],
            hypotheses=[HypothesisDraft(statement=WRONG_STATEMENT, rationale="simplest", region="identity"),
                        HypothesisDraft(statement=MIRROR_STATEMENT, rationale="mirrored", region="flip")],
        )
    if schema is LocalOut:
        m = _LOCAL.search(prompt)
        if not m:
            return LocalOut(notes="nothing was run")
        hid, path, got, total = m.groups()
        rel = "supports" if got == total else "refutes"
        return LocalOut(
            file_path=path, notes=f"reproduces {got} of {total}", done=True,
            observations=[ObservationDraft(
                content=f"The artifact of {hid} reproduces {got} of {total} given pairs.",
                region="candidate runs", verdicts=[VerdictDraft(hypothesis=hid, relation=rel, why="run")],
            )],
        )
    if schema is LocalBatchOut:
        found = _LOCAL.findall(prompt)
        results, observations = [], []
        for hid, path, got, total in found:
            rel = "supports" if got == total else "refutes"
            results.append(LocalResult(hypothesis=hid, file_path=path, notes=f"reproduces {got} of {total}", done=True))
            observations.append(ObservationDraft(
                content=f"The artifact of {hid} reproduces {got} of {total} given pairs.",
                region="candidate runs", verdicts=[VerdictDraft(hypothesis=hid, relation=rel, why="run")],
            ))
        return LocalBatchOut(results=results, observations=observations)
    if schema is EvidenceOut:
        return EvidenceOut(summary="the local runs already separate them")
    if schema is SelectOut:
        return SelectOut(chosen=[hid for hid, _s, st in _HYP.findall(prompt) if st == "pending"])
    if schema is ReviseOut:
        ops = []
        m = _DECIDE.search(prompt)
        if m:
            pairs = [(hid.strip(), _SEEN.get(hid.strip(), "")) for hid in m.group(1).split(",")]
        else:
            pairs = [(hid, st) for hid, st, status in _HYP.findall(prompt) if status == "tested"]
        for hid, statement in pairs:
            if statement == MIRROR_STATEMENT:
                ops.append(ReviseOp(hypothesis=hid, op="refine", statement=REVISED_STATEMENT,
                                    rationale="mirrored along the other axis"))
            elif statement == WRONG_STATEMENT:
                ops.append(ReviseOp(hypothesis=hid, op="shelve", rationale="reproduces no pair"))
            else:
                ops.append(ReviseOp(hypothesis=hid, op="keep", rationale="reproduces every pair"))
        return ReviseOut(ops=ops)
    if schema is FinalOut:
        # A reader would take the artifact whose test reproduced every pair; the
        # first one listed is the fallback.
        listed = prompt.split("**Hypotheses, best first**", 1)[-1]
        for block in re.split(r"\n(?=- \[h\d+\])", listed):
            m = re.search(r"local test notes: reproduces (\d+) of (\d+)", block)
            art = _ARTIFACT.search(block)
            if m and art and m.group(1) == m.group(2):
                return FinalOut(file_path=art.group(1), confidence=0.9)
        m = _ARTIFACT.search(listed)
        return FinalOut(file_path=m.group(1) if m else "", confidence=0.9)
    return "ok"


def scripted_tools_for(tag: str):
    """The local stage runs its candidate first, then every stage submits.
    `tag` keeps concurrent runs' artifact files apart."""
    def responder(prompt: str, tools: list[dict[str, Any]]) -> dict[str, Any] | None:
        names = {t.get("name") for t in tools}
        if "submit_local_batch" in names and "run_python" in names and "**Hypotheses under test**" in prompt:
            hyps = _under_test(prompt)
            if hyps:
                code = "\n".join(_snippet(hid, st, _path(hid, tag)) for hid, st in hyps)
                return {"name": "run_python", "input": {"code": code}}
        if "submit_local" in names and "run_python" in names and "**Hypothesis under test**" in prompt:
            hyps = [(h, s) for h, s, _st in _HYP.findall(prompt) if s in PROGRAMS]
            if hyps:
                hid, statement = hyps[0]
                return {"name": "run_python", "input": {"code": _snippet(hid, statement, _path(hid, tag))}}
        for name, schema in SUBMIT_SCHEMAS.items():
            if name in names:
                return {"name": name, "input": scripted(prompt, schema).model_dump()}
        return None
    return responder


#: A ready-made tool responder for tests that need only one run at a time.
scripted_tools = scripted_tools_for(f"shared-{os.getpid()}")


async def run(mode: str = "staged", verbose: bool = False, params: dict[str, Any] | None = None,
              inspect: Any = None) -> dict[str, Any]:
    """`params` adds to the method's (an ablation switch, say); `inspect`, if
    given, is called with the runs directory before it is deleted."""
    with tempfile.TemporaryDirectory() as tmp:
        write_synthetic_tasks(Path(tmp))
        cfg = Config(
            benchmark=BENCHMARK, method="sheldon", split="eval",
            max_rounds=5, max_calls=None, max_usd=None, concurrency=3,
            cache=False, resume=False, tag=f"smoke-{mode}",
            params={"mode": mode, "max_regions": 2, **(params or {}),
                    "benchmark_opts": {"root": str(Path(tmp) / BENCHMARK), "allow_code_exec": True}},
        )
        os.environ["SHELDON_RUNS"] = str(Path(tmp) / "runs")
        try:
            llm = FakeLLM(responder=scripted, tool_responder=scripted_tools_for(f"{mode}-{os.getpid()}"))
            summary = await run_experiment(cfg, llm=llm, echo=verbose)
            summary["max_rounds"] = cfg.max_rounds
            if inspect is not None:
                inspect(Path(tmp) / "runs")
            # The hypothesis map opens with two regions and the cap is two, so
            # every task's round 2 must have merged them before exploring.
            traces = list((Path(tmp) / "runs").glob("*/traces/*.jsonl"))
            summary["merged"] = sum(
                1 for t in traces for line in t.read_text(encoding="utf-8").splitlines()
                if '"merge.done"' in line and '"merged": ["h: flip + identity -> symmetry' in line
            )
            return summary
        finally:
            os.environ.pop("SHELDON_RUNS", None)


def main(verbose: bool = False) -> int:
    ok = True
    for mode in ("staged", "session"):
        hd = asyncio.run(run(mode, verbose))
        # Round 3 has nothing new to test: stopping there is the loop's own rule.
        hd_ok = (hd["n"] == 3 and hd["score"] == 1.0 and hd["errors"] == 0 and hd["mean_rounds"] == 3
                 and hd["merged"] == 3)
        print(f"[{'PASS' if hd_ok else 'FAIL'}] smoke sheldon ({mode}): n={hd['n']} "
              f"score={hd['score']} errors={hd['errors']} rounds={hd['mean_rounds']} merged={hd['merged']}")
        if not hd_ok:
            print(json.dumps(hd, indent=2, default=str))
        ok = ok and hd_ok
    return 0 if ok else 1
