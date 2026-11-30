"""The triage stage: recover relevant papers the run saw but did not list.

Why: on the 10-disease OMIM eval, 19/22 gold references appear somewhere in
SHELDON's PubMed retrievals but only 14 reach the final answer. Finalize lists
only papers it explicitly verified; everything else the run saw is dropped.

What it does, after finalize:
  1. candidates  every PMID in the run's retrieval record, minus the answer
  2. prefilter   the task's gene symbol appears in the title or abstract
                 (OMIM symbols like "DEE42B" are almost never in papers -- 1 of 19
                 gold titles -- so the gene is the useful key)
  3. abstracts   fetched for candidates that only have a title (search hits)
  4. judge       an LLM reads the candidates in batches, with the disease name,
                 symbol, MIM number, gene, and the papers already in the answer
                 as context, and keeps those that belong
  5. merge       answer = finalize's answer + kept candidates

Params (all `-p triage_*=...`):
  triage                  on/off (default true)
  triage_max_candidates   cap on judged candidates, ranked by how often the run
                          retrieved them (default 120)
  triage_batch            papers per judge call (default 12)
  triage_abstract_chars   abstract length shown per paper (default 1500)
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from sheldon.core.types import RunContext, Task, Usage

# -- schema -------------------------------------------------------------------


class Decision(BaseModel):
    pmid: str
    keep: bool
    reason: str = Field(default="", description="at most 15 words")


class TriageOut(BaseModel):
    decisions: list[Decision]


SYSTEM = """You curate the reference list of an OMIM rare-disease entry. You are shown papers a \
literature search retrieved and decide, for each, whether it belongs in this disease's references."""

PROMPT = """Disease: {disease}
Symbol: {symbol}
OMIM phenotype number: {mim}
Gene: {gene}

Papers the search already listed for this disease (context only: they may include papers on a
sibling subtype, so do not copy their inheritance or phenotype without checking the disease name):
{accepted}

KEEP a paper if it
- reports patients or families with THIS disease (or the same phenotype caused by {gene}), or
- establishes {gene} as the cause of this phenotype, or
- is a functional or animal-model study of {gene} that explains this phenotype.

Mind the subtype. Numbered subtypes (e.g. "42" vs "42B") are often the same gene with different
inheritance (heterozygous / dominant vs biallelic / recessive) or a different phenotype. Work out
which subtype this is from the disease name and symbol. A paper that only describes a
sibling subtype is DROPPED unless it also describes this one.

DROP papers that mention {gene} only in passing: large gene panels, unrelated phenotypes, reviews of
other diseases, or papers on other genes.

Decide every paper below. Give each a reason of at most 15 words.

Papers:
{papers}"""


# -- candidates ---------------------------------------------------------------


def _collect(record: list[Any]) -> tuple[dict[str, dict[str, str]], Counter]:
    """Every paper in the retrieval record: pmid -> {title, abstract}, and how
    many retrievals returned it (a cheap relevance signal for the cap)."""
    papers: dict[str, dict[str, str]] = {}
    hits: Counter = Counter()
    for r in record:
        for e in getattr(r.result, "evidence", None) or []:
            if not isinstance(e, dict) or not e.get("pmid"):
                continue
            pmid = str(e["pmid"])
            rec = papers.setdefault(pmid, {"title": "", "abstract": ""})
            rec["title"] = rec["title"] or str(e.get("title", ""))
            rec["abstract"] = rec["abstract"] or str(e.get("abstract", ""))
            hits[pmid] += 1
    return papers, hits


async def _fill_abstracts(ctx: RunContext, papers: dict[str, dict[str, str]], pmids: list[str]) -> None:
    need = [p for p in pmids if not papers[p]["abstract"]]
    if not need:
        return
    try:
        from sheldon.benchmarks.omim import eutils, parse_efetch  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return
    for i in range(0, len(need), 100):
        try:
            xml = await eutils("efetch.fcgi", db="pubmed", id=",".join(need[i:i + 100]), retmode="xml")
        except Exception as e:  # noqa: BLE001 - a judge on titles alone is still a judge
            ctx.trace.log("triage.fetch_error", error=str(e)[:300])
            continue
        for rec in parse_efetch(xml):
            if rec["pmid"] in papers:
                papers[rec["pmid"]]["abstract"] = rec["abstract"]


# -- the stage ----------------------------------------------------------------


async def triage(task: Task, ctx: RunContext, answer: list[str], param: Any) -> tuple[list[str], Usage, dict]:
    """Return (answer + kept PMIDs, usage, report)."""
    usage = Usage()
    inp = (task.payload or {}).get("input", {})
    gene = str(inp.get("gene") or "").strip()
    record = ctx.tools.record if ctx.tools is not None else []
    if not gene or not record:
        return answer, usage, {"skipped": "no gene or no retrievals"}

    papers, hits = _collect(record)
    in_answer = {str(p) for p in answer}
    gene_re = re.compile(rf"\b{re.escape(gene)}\b", re.IGNORECASE)
    cands = [p for p in papers if p not in in_answer and gene_re.search(papers[p]["title"] + " " + papers[p]["abstract"])]
    cap = int(param("triage_max_candidates", 120))
    cands = sorted(cands, key=lambda p: -hits[p])[:cap]
    report: dict[str, Any] = {"n_seen": len(papers), "n_candidates": len(cands), "decisions": []}
    if not cands:
        return answer, usage, report

    await _fill_abstracts(ctx, papers, cands + [p for p in in_answer if p in papers])
    n_chars = int(param("triage_abstract_chars", 1500))
    accepted = "\n".join(f"- PMID {p}: {papers[p]['title']}" for p in answer if p in papers) or "(none)"

    async def judge(chunk: list[str]) -> list[Decision]:
        body = "\n\n".join(
            f"PMID {p}\nTitle: {papers[p]['title']}\nAbstract: {papers[p]['abstract'][:n_chars] or '(not available)'}"
            for p in chunk
        )
        prompt = PROMPT.format(
            disease=inp.get("disease", ""), symbol=inp.get("symbol", ""),
            mim=inp.get("phenotype_mim_number", task.id), gene=gene, accepted=accepted, papers=body,
        )
        res = await ctx.llm.complete(prompt, system=SYSTEM, schema=TriageOut, tag="triage")
        ctx.budget.charge(res.usage)
        nonlocal usage
        usage += res.usage
        out: TriageOut | None = res.parsed
        return [d for d in (out.decisions if out else []) if str(d.pmid).strip() in chunk]

    batch = int(param("triage_batch", 12))
    results = await asyncio.gather(*(judge(cands[i:i + batch]) for i in range(0, len(cands), batch)))
    kept = []
    for decisions in results:
        for d in decisions:
            pmid = str(d.pmid).strip()
            report["decisions"].append({"pmid": pmid, "keep": d.keep, "reason": d.reason,
                                        "title": papers[pmid]["title"][:150]})
            if d.keep and pmid not in in_answer and pmid not in kept:
                kept.append(pmid)
    report["kept"] = kept
    ctx.trace.log("triage", n_seen=len(papers), n_candidates=len(cands), kept=kept,
                  decisions=report["decisions"])
    return list(answer) + kept, usage, report
