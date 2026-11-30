"""Continue a finished run instead of starting one.

`-p resume_from=<run id or directory>` opens the round loop on the belief
state another run ended with, so a second $20 answers "what does more of this
buy" rather than "what does a different draw look like".

Why this file and not the LLM cache: replay is not continuation. A cached call
is charged what it cost, so a run with a raised cap does arrive at the old
stopping point having spent the old budget -- but only while every request
matches byte for byte, and the concurrent local loops break that inside round
one. A probe result that carries a shared counter reads differently depending
on which loop got there first, so the text fed back differs from last time, the
next request misses, and a conversation that misses its prefix once never hits
again.

Four things have to come back or the continuation is not one:

  state        the hypotheses, observations, regions and per-round history,
               from `predictions.jsonl`'s `belief` -- the snapshot is already
               written there for every task that finished
  round        the round counter, so the loop opens at 16 and the prompts say
               so; `rounds` is then how many *more* to run
  the oracle   `Benchmark.probe_state`: the objective's call budget continues
               where it stopped, not at zero
  retrievals   the record and its files. Observations cite `r285`; without
               the entry behind it a resumed stage reads a citation of nothing

What deliberately does not come back is the money. `Budget` starts fresh,
because a fresh cap is the whole point -- the first run's spend is already
recorded in its own summary.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from sheldon.core.io import opaque_name, runs_root
from sheldon.core.probes import ProbeResult, Retrieval
from sheldon.methods.sheldon.run import Run
from sheldon.methods.sheldon.state import State


def _run_dir(spec: str) -> Path:
    """A path, a run id, or a tagged prefix -- the last of which is how a
    per-task run is named (`...__<tag>__<hash>`)."""
    p = Path(spec)
    if p.is_dir():
        return p
    root = runs_root()
    direct = root / spec
    if direct.is_dir():
        return direct
    matches = sorted(root.glob(f"*{spec}*"))
    if not matches:
        raise FileNotFoundError(f"resume_from: no run directory matches {spec!r}")
    if len(matches) > 1:
        raise ValueError(f"resume_from: {spec!r} matches {len(matches)} runs: {[m.name for m in matches]}")
    return matches[0]


def _prediction(run_dir: Path, task_id: str) -> dict[str, Any]:
    path = run_dir / "predictions.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"resume_from: {path} does not exist")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("task_id") == task_id:
            if row.get("error"):
                # A row with an error never answered, so there is no state
                # behind it -- resuming onto one would continue a run that
                # did not happen.
                raise ValueError(f"resume_from: {task_id} ended in an error: {row['error']}")
            return row
    raise KeyError(f"resume_from: {run_dir.name} has no row for task {task_id}")


def _retrieval_files(run_dir: Path, task_id: str) -> list[Path]:
    d = run_dir / "retrievals" / opaque_name(task_id)
    if not d.is_dir():
        return []
    # r1, r2, ... r1959: numeric order, not the lexicographic order glob gives,
    # or the record is rebuilt with its ids shuffled and `r285` names a
    # different lookup than the observation citing it meant.
    def key(p: Path) -> tuple[int, str]:
        stem = p.stem
        return (int(stem[1:]), stem) if stem[1:].isdigit() else (1 << 30, stem)

    return sorted(d.glob("r*.json"), key=key)


def _restore_retrievals(run: Run, run_dir: Path, limit: int | None = None) -> int:
    """Rebuild `ProbeSet.record` from the files the prior run wrote, and copy
    them into this run's directory so a shell can still read them back. With
    `limit`, only the first `limit` of them: what had been retrieved by then."""
    tools = run.ctx.tools
    if tools is None:
        return 0
    files = _retrieval_files(run_dir, run.task.id)
    if limit is not None:
        files = files[:limit]
    if not files:
        return 0
    target = getattr(tools, "record_dir", None)
    for path in files:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        probe = tools.probes.get(entry.get("tool", ""))
        if probe is None:
            # A probe this run does not offer: keep the slot so the numbering
            # stays aligned with the observations' citations, and let the file
            # carry the content.
            probe = next(iter(tools.probes.values()), None)
            if probe is None:
                break
        result = ProbeResult(
            summary=entry.get("summary", ""),
            ok=bool(entry.get("ok", True)),
            evidence=list(entry.get("evidence") or []),
        )
        tools.record.append(Retrieval(entry.get("id", f"r{len(tools.record) + 1}"),
                                      probe, dict(entry.get("arguments") or {}), result))
        if target is not None:
            try:
                Path(target).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, Path(target) / path.name)
            except OSError:
                target = None  # one directory's worth of noise, not one per file
    return len(files)


def _measured(run_dir: Path, task_id: str, probe: str, key: str) -> dict[str, dict[str, Any]]:
    """What the objective probe measured, read back out of the retrievals.

    The prior run never wrote `probe_state` -- it had no reason to -- so the
    per-call files are where its measurements live. Every objective-probe
    entry carries the whole result as evidence, which is exactly what
    `_measured` holds.
    """
    out: dict[str, dict[str, Any]] = {}
    for path in _retrieval_files(run_dir, task_id):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if entry.get("tool") != probe or not entry.get("ok", True):
            continue
        for item in entry.get("evidence") or []:
            if isinstance(item, dict) and item.get(key) and not item.get("error"):
                out[str(item[key])] = item
    return out


def _events(run_dir: Path, task_id: str) -> list[dict[str, Any]]:
    from sheldon.runner import _safe  # noqa: PLC0415 - the runner names the trace

    path = run_dir / "traces" / f"{_safe(task_id)}.jsonl"
    out = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _last_notes(run_dir: Path, task_id: str, hid: str, upto: int) -> str:
    """What the hypothesis's last candidate analysis up to round `upto` wrote
    in `notes`, read from that call's codex log (its final message is the
    `submit_local` JSON). Empty where there is none."""
    from sheldon.runner import _safe  # noqa: PLC0415

    best: tuple[int, int, str] | None = None
    traces = run_dir / "traces"
    # One call per hypothesis (`candidate_analysis.<hid>.<i>`) or one call for
    # the round's batch (`candidate_analysis.batch.<i>`), whose final message
    # carries a `results` entry per hypothesis.
    for path in [*traces.glob(f"{_safe(task_id)}.codex.r*.candidate_analysis.{hid}.*.log"),
                 *traces.glob(f"{_safe(task_id)}.codex.r*.candidate_analysis.batch.*.log")]:
        m = re.search(r"\.codex\.r(\d+)\.candidate_analysis\.[^.]+\.(\d+)\.log$", path.name)
        if not m or int(m.group(1)) > upto:
            continue
        notes = _notes_in(path, hid)
        if notes is not None and (best is None or (int(m.group(1)), int(m.group(2))) > best[:2]):
            best = (int(m.group(1)), int(m.group(2)), notes)
    return best[2] if best else ""


def _notes_in(path: Path, hid: str) -> str | None:
    """`notes` from a local-test call's final JSON for `hid`: the message
    itself, or its `results` entry for `hid` in a batch. None where the call
    has no answer for `hid`: a batch that did not include it. A call of its
    own always answers for its hypothesis, with "" when it left no JSON."""
    own = ".candidate_analysis.batch." not in path.name
    for line in reversed(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        line = line.strip()
        if not (line.startswith("{") and '"notes"' in line):
            continue
        try:
            out = json.loads(line)
        except ValueError:
            continue
        if isinstance(out.get("results"), list):
            hit = next((r for r in out["results"] if str(r.get("hypothesis", "")).strip() == hid), None)
            return str(hit.get("notes") or "").strip()[:600] if hit else None
        return str(out.get("notes") or "").strip()[:600]
    return "" if own else None


def at_round(run_dir: Path, task_id: str, snapshot: dict[str, Any], k: int) -> tuple[State, int] | None:
    """The state as it stood when round `k` closed, cut down from the run's
    final snapshot, and how many retrievals had been made by then. None when
    the task never closed round `k`.

    Exact: which hypotheses and observations existed (their `born` and
    `round`), each hypothesis's status (that round's `round.done`), the
    retrieval count (`tool` events before it). Recovered: each hypothesis's
    local-test notes, from its last candidate analysis's codex log up to round
    `k`. Approximate: region names, which carry any merge made later, and a
    shelved hypothesis's reason when it was shelved again after `k`.
    """
    events = _events(run_dir, task_id)
    closed = next((e for e in events if e.get("kind") == "round.done" and e.get("round") == k), None)
    if closed is None:
        return None
    s = State.restore(snapshot)
    tested, shelved = set(closed.get("tested") or []), set(closed.get("shelved") or [])
    s.hypotheses = {hid: h for hid, h in s.hypotheses.items() if (h.born or 0) <= k}
    for h in s.hypotheses.values():
        h.status = "tested" if h.id in tested else "shelved" if h.id in shelved else "pending"
        h.notes = _last_notes(run_dir, task_id, h.id, k)
        if h.touched > k:
            h.reason = "set aside" if h.status == "shelved" else ""
            h.repair = ""
            h.touched = k
    s.observations = {oid: o for oid, o in s.observations.items() if (o.round or 0) <= k}
    for o in s.observations.values():
        o.verdicts = {hid: v for hid, v in o.verdicts.items() if hid in s.hypotheses}
    s.best_by_round, s.obs_by_round = s.best_by_round[:k], s.obs_by_round[:k]
    s.tested_by_round = {r: v for r, v in s.tested_by_round.items() if r <= k}
    retrieved = sum(1 for e in events if e.get("kind") == "tool" and e.get("t", 0) <= closed.get("t", 0))
    return s, retrieved


def apply(run: Run) -> int:
    """Restore `resume_from` onto this run. Returns the round it left off at."""
    spec = str(run.param("resume_from", "") or "").strip()
    if not spec:
        return 0
    run_dir = _run_dir(spec)
    row = _prediction(run_dir, run.task.id)
    snapshot = row.get("belief") or {}
    if not snapshot.get("hypotheses"):
        raise ValueError(f"resume_from: {run_dir.name} has no belief state for {run.task.id}")
    run.state = State.restore(snapshot)
    rounds = int(row.get("rounds") or snapshot.get("round") or len(run.state.best_by_round))
    # `resume_round: k` opens on the state as it stood when round k closed,
    # with only the retrievals made by then -- e.g. to ask the closing call
    # what the run would have answered had it stopped there (`rounds: 0`).
    limit = None
    upto = run.param("resume_round", None)
    if upto is not None and int(upto) < rounds:
        cut = at_round(run_dir, run.task.id, snapshot, int(upto))
        if cut is None:
            raise ValueError(f"resume_round: {run.task.id} never closed round {upto}")
        run.state, limit = cut
        rounds = int(upto)

    benchmark = run.ctx.benchmark
    probe = str(getattr(benchmark, "objective_probe", "") or "")
    key = "smiles" if probe == "dock_molecule" else ""
    measured: dict[str, dict[str, Any]] = {}
    if probe and key and hasattr(benchmark, "restore_probe_state"):
        measured = _measured(run_dir, run.task.id, probe, key)
        benchmark.restore_probe_state(run.task, measured)
    n_retrievals = _restore_retrievals(run, run_dir, limit)

    run.resumed = rounds
    run.ctx.trace.log(
        "resume",
        run_dir=str(run_dir),
        round=rounds,
        hypotheses=len(run.state.hypotheses),
        observations=len(run.state.observations),
        best=run.state.best(),
        measured=len(measured),
        retrievals=n_retrievals,
        prior_cost_usd=round(float((row.get("usage") or {}).get("cost_usd") or 0.0), 4),
    )
    return rounds
