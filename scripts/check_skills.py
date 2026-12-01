#!/usr/bin/env python
"""Check, stage by stage, whether a run's skills reached SHELDON and were followed.

    python scripts/check_skills.py runs/<run_dir>                       # reach only
    python scripts/check_skills.py runs/<run_dir> --marker CANARY-7Q    # canary skill
    python scripts/check_skills.py runs/<run_dir> --min-year 2024       # "only papers from 2024 on"

For a `skills_mode: select` run it also reports, per task, the skill plan the
task chose (which skills for which stage) and why, and at the end how often
each skill was chosen for each stage. The choosing call itself is shown only
the menu, so it is not counted. Under `select` a stage given no skills still
carries a "Skills for this stage" note but no "### Skill:" heading, so its
`reached` reads NO by design.

For every task and every stage call it reports:

  reached  the skills block ("### Skill:") was in what that call was sent
  obeyed   (--marker) the marker is in what that call answered

The tool-loop stages are read from the task's trace (`llm` events: what was
sent is the system prompt and messages, what came back is the text and tool
calls). Codex's are read from its logs: what follows `user` is what it was sent,
what follows `codex` is what it answered. A session turn (`session.select`) is
sent the whole conversation, explore's message with the skills included, so it
counts as reached through that.

With --min-year, each task's final answer is checked against the publication
years the run's own PubMed results gave for those PMIDs, and the PubMed queries
are counted that carried a date filter ([dp], [pdat], or a year range).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

SKILL_MARK = "### Skill:"
DATE_FILTER = re.compile(r"\[(dp|pdat|pubdate|edat|crdt)\]|\b(19|20)\d\d\s*:\s*(19|20|30)\d\d\b", re.I)


def stage_name(tag: str) -> str:
    return (tag or "?").replace("session.", "")


def llm_rows(trace: list[dict], marker: str | None):
    for e in trace:
        if e.get("kind") != "llm":
            continue
        sent = f"{e.get('system') or ''}\n{json.dumps(e.get('messages') or '', ensure_ascii=False)}"
        got = f"{e.get('text') or ''}\n{json.dumps(e.get('tool_use') or '', ensure_ascii=False)}"
        calls = [c.get("name", "") for c in (e.get("tool_use") or []) if isinstance(c, dict)]
        # A turn that only called search tools wrote no free text to mark (and
        # the canary says never to mark a query): it is not a miss.
        search_only = calls and not (e.get("text") or "").strip() and not any(
            n.startswith("submit") for n in calls)
        obeyed = None if not marker else ("search" if search_only else marker in got)
        yield stage_name(e.get("tag")), SKILL_MARK in sent, obeyed


def codex_rows(run_dir: str, task: str, marker: str | None):
    for path in sorted(glob.glob(os.path.join(run_dir, "traces", f"{task}.codex.*.log"))):
        text = open(path, encoding="utf-8", errors="ignore").read()
        # The log echoes the message under `user`, then codex's turns under `codex`.
        head, _, tail = text.partition("\ncodex\n")
        sent = head.split("\nuser\n", 1)[-1]
        part = os.path.basename(path).split(".codex.", 1)[1].rsplit(".log", 1)[0]
        rnd, _, what = part.partition(".")
        what = what.replace("candidate_analysis.", "codex.").replace("batch.1", "test")
        yield f"{what} ({rnd})", SKILL_MARK in sent, (marker in tail) if marker else None


def years_seen(run_dir: str) -> dict[str, int]:
    """PMID -> publication year, from every PubMed result the run retrieved."""
    out: dict[str, int] = {}
    for path in glob.glob(os.path.join(run_dir, "retrievals", "**", "*"), recursive=True):
        if os.path.isdir(path):
            continue
        try:
            data = json.load(open(path, encoding="utf-8", errors="ignore"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            continue
        rows = data.get("evidence") if isinstance(data, dict) else None
        for r in rows or []:
            if isinstance(r, dict) and r.get("pmid") and str(r.get("year") or "")[:4].isdigit():
                out[str(r["pmid"])] = int(str(r["year"])[:4])
    return out


def queries(run_dir: str, task: str) -> list[str]:
    """Every PubMed query the task ran, the tool loop's and codex's alike: each
    call is saved under retrievals/<the task's folder>/ with its arguments."""
    folders = {}
    path = os.path.join(run_dir, "task_folders.json")
    if os.path.exists(path):
        folders = json.load(open(path))
    folder = folders.get(task) or next((f for f, t in folders.items() if t == task), None)
    qs = []
    if folder is None:
        return qs
    for f in glob.glob(os.path.join(run_dir, "retrievals", folder, "*.json")):
        try:
            data = json.load(open(f, encoding="utf-8", errors="ignore"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(data, dict) and data.get("tool") == "pubmed_search":
            m = re.search(r"['\"]query['\"]\s*:\s*(['\"])(.*?)\1\s*,\s*['\"]max_results", str(data.get("arguments", "")), re.S)
            qs.append(m.group(2) if m else str(data.get("arguments", "")))
    return qs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--marker", help="text the canary skill asks every stage to write")
    ap.add_argument("--min-year", type=int, help="the year the answer's papers must be from or after")
    args = ap.parse_args()
    run_dir = args.run_dir.rstrip("/")
    if not os.path.isdir(os.path.join(run_dir, "traces")):
        sys.exit(f"no traces/ under {run_dir}")

    traces = sorted(p for p in glob.glob(os.path.join(run_dir, "traces", "*.jsonl"))
                    if ".codex." not in os.path.basename(p))
    preds = {}
    if os.path.exists(os.path.join(run_dir, "predictions.jsonl")):
        for line in open(os.path.join(run_dir, "predictions.jsonl")):
            p = json.loads(line)
            preds[p["task_id"]] = p
    years = years_seen(run_dir) if args.min_year else {}

    totals = defaultdict(lambda: [0, 0, 0])   # stage -> [calls, reached, obeyed]
    picked: dict[str, dict[str, list[str]]] = {}   # select runs: task -> stage -> skills
    offered: list[str] = []
    for path in traces:
        task = os.path.basename(path)[: -len(".jsonl")]
        trace = [json.loads(line) for line in open(path, encoding="utf-8")]
        loaded = [e for e in trace if e.get("kind") == "skills"]
        if loaded and loaded[0].get("mode") == "select":
            ev = loaded[0]
            plan = ev.get("plan") or {}
            picked[task] = plan
            offered = ev.get("offered") or offered
            print(f"\n=== {task}   skill plan (library: {ev.get('offered')})")
            for stage, names in plan.items():
                print(f"  {stage:<22} {', '.join(names) if names else '-'}")
            if ev.get("reason"):
                print(f"  why: {ev['reason']}")
            if ev.get("unknown"):
                print(f"  names not in the library, dropped: {ev['unknown']}")
        else:
            names = [s["name"] for s in loaded[0]["skills"]] if loaded else []
            print(f"\n=== {task}   skills loaded: {names or 'none'}")
        print(f"  {'stage':<32} {'reached':<8} {'obeyed' if args.marker else ''}")
        rows = [*llm_rows(trace, args.marker), *codex_rows(run_dir, task, args.marker)]
        for stage, reached, obeyed in rows:
            if stage == "choose_skills":
                continue           # shown the menu, not the skills: not a stage that should carry them
            key = re.sub(r" \(r\d+\)$", "", stage)
            t = totals[key]
            t[0] += 1
            t[1] += int(reached)
            if obeyed == "search":
                t[0] -= 1          # not a call that could carry the marker
                t[1] -= reached
            t[2] += obeyed is True
            mark = "" if obeyed is None else ("search" if obeyed == "search" else ("yes" if obeyed else "NO"))
            print(f"  {stage:<32} {'yes' if reached else 'NO':<8} {mark}")
        if args.min_year:
            answer = [str(x) for x in (preds.get(task, {}).get("answer") or [])]
            known = [p for p in answer if p in years]
            ok = [p for p in known if years[p] >= args.min_year]
            qs = queries(run_dir, task)
            dated = [q for q in qs if DATE_FILTER.search(q)]
            print(f"  answer: {len(answer)} papers, {len(ok)}/{len(known)} with a known year are >= {args.min_year}"
                  + (f"; year unknown for {len(answer) - len(known)}" if len(answer) > len(known) else ""))
            for p in answer:
                print(f"    {p}  {years.get(p, '?')}")
            print(f"  PubMed queries with a date filter: {len(dated)}/{len(qs)}")

    if picked:
        stages = list(next(iter(picked.values())).keys())
        names = offered or sorted({n for p in picked.values() for v in p.values() for n in v})
        print(f"\n=== skill plans (select): tasks choosing each skill, by stage (of {len(picked)})")
        print(f"  {'stage':<22} " + " ".join(f"{n[:18]:>18}" for n in names) + f" {'(none)':>8}")
        for stage in stages:
            row = [sum(n in p.get(stage, []) for p in picked.values()) for n in names]
            none = sum(not p.get(stage) for p in picked.values())
            print(f"  {stage:<22} " + " ".join(f"{c:>18}" for c in row) + f" {none:>8}")

    print("\n=== all tasks, by stage")
    print(f"  {'stage':<26} {'calls':>5} {'reached':>8} {'obeyed' if args.marker else ''}")
    for stage, (n, r, o) in sorted(totals.items()):
        extra = f"{o:>4}/{n}" if args.marker else ""
        print(f"  {stage:<26} {n:>5} {r:>5}/{n:<3} {extra}")


if __name__ == "__main__":
    main()
