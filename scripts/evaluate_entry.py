"""Evaluate a generated entry against the real OMIM entry.

    python scripts/evaluate_entry.py 621600            (with SHELDON's environment: .venv/bin/python)
    python scripts/evaluate_entry.py 621600 --model gpt-5.6-terra

Needs:
    <judge>/generated/<MIM>.md                 the entry (scripts/generate_entry.py)
    data/omim_text/<MIM>.md                    the real OMIM entry, pasted from omim.org (gitignored)
    <judge>/sliders/<MIM>/.../Finding/05_final_table.csv     the papers' findings (SLIDERS)
    data/sliders_omim/<MIM>/.../Finding/05_final_table.csv   OMIM's claims, from
        `run_sliders_disease.py <MIM> --omim` (SLIDERS on the OMIM entry alone, same schema).
        If missing, OMIM's claims are extracted here with one model call instead (--claims llm).

Three evaluations, all graded by a model (gpt-5.4-mini by default):

1. Claim comparison. OMIM's entry and the papers are broken into atomic claims by the same
   extractor (SLIDERS, same categories). For every OMIM claim: is it among the papers'
   findings (retrieval + extraction), and is it in the generated entry (generation)? That is
   a funnel per section: OMIM claims -> supported by the papers -> stated in our entry. Paper
   findings that match no OMIM claim are candidates for information OMIM does not have.
2. Section comparison. For each OMIM section: is there a matching generated section, how
   similar is it (1-5), what is missing, what is extra.
3. LLM rubric. Coherence, relevance, completeness, accuracy, citations, 1-5 each, with a reason.

Writes <judge>/generated/<MIM>.eval.json and <MIM>.eval.md. They hold scores and short
paraphrased claims, not OMIM's text. The grader is a model: spot-check its calls.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_entry as gen  # noqa: E402
from select_papers import JUDGE  # noqa: E402

DEFAULT_MODEL = "gpt-5.4-mini"
BATCH = 20
Verdict = Literal["yes", "partly", "no"]


# -- schemas --------------------------------------------------------------------------

class Score(BaseModel):
    reason: str = Field(description="One or two sentences justifying the score")
    score: int = Field(ge=1, le=5)


class RubricOut(BaseModel):
    coherence: Score
    relevance: Score
    completeness: Score
    accuracy: Score
    citations: Score


class SectionCmp(BaseModel):
    omim_section: str
    generated_section: str = Field(description="The matching section of the generated entry, or '' if none")
    similarity: int = Field(ge=1, le=5, description="1 = nothing in common, 5 = same content")
    missing: list[str] = Field(default_factory=list, description="Key points in OMIM's section absent from ours")
    extra: list[str] = Field(default_factory=list, description="Points in ours that OMIM's section does not have")


class SectionsOut(BaseModel):
    sections: list[SectionCmp]


class ClaimMatch(BaseModel):
    id: str
    verdict: Verdict
    finding_ids: list[str] = Field(default_factory=list, description="IDs of the findings that state it ([] for the entry check)")


class MatchesOut(BaseModel):
    matches: list[ClaimMatch]


class Claim(BaseModel):
    category: str = Field(description="phenotype, onset, imaging, inheritance, variant, mechanism, animal model, treatment, or prognosis")
    finding: str = Field(description="One short self-contained statement")


class ClaimsOut(BaseModel):
    claims: list[Claim]


# -- prompts --------------------------------------------------------------------------

RUBRIC_SYSTEM = """You grade an OMIM-style entry about a rare genetic disease, written by a system from the literature, against the real OMIM entry for the same disease. Score each criterion 1-5 (5 best) and give a short reason:
- coherence: is it well organized and readable as an encyclopedia entry?
- relevance: does it stay on this disease (not other genes or disorders)?
- completeness: how much of what the real OMIM entry covers does it cover?
- accuracy: are its statements correct, judged against the real entry? Statements the real entry does not mention are not errors unless they contradict it.
- citations: does every claim cite a source, and does the citing look appropriate?
Write the reason first, then the score."""

SECTIONS_SYSTEM = """You compare an OMIM-style entry written by a system with the real OMIM entry for the same disease, section by section. For every section of the REAL entry: name the generated section that covers the same ground ('' if none), rate how similar their content is (1 = nothing in common, 5 = same content), and list briefly the key points missing from the generated one and the points it has that the real section does not. Paraphrase; do not copy long passages."""

ENTRY_SYSTEM = """For each numbered claim from the real OMIM entry, decide whether the generated entry below states it: yes (states it), partly (states part of it, or something close but less specific), no (does not). Judge meaning, not wording. Return one verdict per claim id."""

FINDINGS_SYSTEM = """For each numbered claim from the real OMIM entry, decide whether any of the findings extracted from the literature states it: yes, partly (part of it, or less specific), or no. List the ids of the findings that state it. Judge meaning, not wording. Return one verdict per claim id."""

EXTRACT_SYSTEM = """Break this OMIM entry into atomic claims: one short self-contained statement per clinical, genetic or functional finding (a phenotype, the age of onset, an imaging result, the inheritance, a variant and the patients carrying it, a mechanism, an animal model, a treatment, the prognosis). Give each its category. Leave out the reference list and bibliographic details."""


# -- inputs ---------------------------------------------------------------------------

def entry_text(mim: str, judge_dir: Path = JUDGE) -> str:
    """The generated entry's sections, without our header, references and check."""
    md = (judge_dir / "generated" / f"{mim}.md").read_text(encoding="utf-8")
    start = md.find("\n## ")
    end = md.find("\n## References")
    return md[start:end if end > 0 else None].strip()


def omim_text(mim: str) -> str:
    p = REPO / "data/omim_text" / f"{mim}.md"
    if not p.exists():
        raise FileNotFoundError(f"no OMIM text at {p}: paste the entry from https://omim.org/entry/{mim} there")
    return p.read_text(encoding="utf-8")


def omim_claims_from_sliders(mim: str) -> list[dict] | None:
    p = REPO / "data/sliders_omim" / mim / "intermediate_tables/Finding/05_final_table.csv"
    if not p.exists():
        return None
    out, seen = [], set()
    for r in csv.DictReader(p.open(encoding="utf-8")):
        text = " ".join((r.get("finding") or "").split())
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append({"category": (r.get("category") or "").strip().upper(), "finding": text})
    return out


def _batches(xs: list, n: int = BATCH) -> list[list]:
    return [xs[i:i + n] for i in range(0, len(xs), n)]


# -- the evaluation -------------------------------------------------------------------

async def evaluate(mim: str, model: str = DEFAULT_MODEL, judge_dir: Path = JUDGE, llm=None,
                   claims_source: str = "auto") -> dict:
    entry, real = entry_text(mim, judge_dir), omim_text(mim)
    inputs = gen.load_inputs(mim, judge_dir)
    findings, paper_match = inputs["findings"], inputs.get("match", {})
    fids = {f"F{i + 1}": f for i, f in enumerate(findings)}
    own = llm is None
    if own:
        from sheldon.core.cache import DiskCache  # noqa: PLC0415
        from sheldon.core.io import load_dotenv  # noqa: PLC0415
        from sheldon.core.llm import LLM  # noqa: PLC0415

        load_dotenv()
        llm = LLM(model=model, thinking=False, cache=DiskCache(enabled=True))

    async def ask(system: str, prompt: str, schema, max_tokens: int = 4000):
        res = await llm.complete(prompt, system=system, schema=schema, thinking=False,
                                 max_tokens=max_tokens, tag="evaluate_entry")
        return res.parsed

    try:
        # OMIM's claims: SLIDERS on the OMIM entry, else one extraction call.
        claims = None if claims_source == "llm" else omim_claims_from_sliders(mim)
        source = "SLIDERS on the OMIM entry"
        if claims is None:
            got = await ask(EXTRACT_SYSTEM, f"OMIM entry:\n\n{real}", ClaimsOut, 6000)
            claims = [{"category": c.category.strip().upper(), "finding": c.finding} for c in (got.claims if got else [])]
            source = "model extraction from the OMIM entry (no SLIDERS run on it)"
        cids = {f"C{i + 1}": c for i, c in enumerate(claims)}
        for c in claims:
            c["section"] = gen.section_of(c["category"])

        def claim_list(ids: list[str]) -> str:
            return "\n".join(f"[{i}] ({cids[i]['category'].lower()}) {cids[i]['finding']}" for i in ids)

        finding_list = "\n".join(f"[{k}] PMID {f['pmid']} | {f['category'].lower()} | {f['finding']}"
                                 for k, f in fids.items())
        rubric_t = ask(RUBRIC_SYSTEM, f"REAL OMIM ENTRY:\n\n{real}\n\n---\n\nGENERATED ENTRY:\n\n{entry}", RubricOut, 2000)
        sections_t = ask(SECTIONS_SYSTEM, f"REAL OMIM ENTRY:\n\n{real}\n\n---\n\nGENERATED ENTRY:\n\n{entry}", SectionsOut, 4000)
        entry_ts = [ask(ENTRY_SYSTEM, f"GENERATED ENTRY:\n\n{entry}\n\nCLAIMS:\n{claim_list(b)}", MatchesOut, 3000)
                    for b in _batches(list(cids))]
        find_ts = [ask(FINDINGS_SYSTEM, f"FINDINGS FROM THE LITERATURE:\n{finding_list}\n\nCLAIMS:\n{claim_list(b)}",
                       MatchesOut, 3000) for b in _batches(list(cids))]
        rubric, sections, *rest = await asyncio.gather(rubric_t, sections_t, *entry_ts, *find_ts)
    finally:
        if own:
            await llm.aclose()

    in_entry, in_findings, support = {}, {}, defaultdict(list)
    for out in rest[: len(entry_ts)]:
        for m in (out.matches if out else []):
            if m.id in cids:
                in_entry[m.id] = m.verdict
    for out in rest[len(entry_ts):]:
        for m in (out.matches if out else []):
            if m.id in cids:
                in_findings[m.id] = m.verdict
                support[m.id] = [f for f in m.finding_ids if f in fids]
    for i in cids:  # a claim the grader skipped counts as not found, and is reported
        in_entry.setdefault(i, "no")
        in_findings.setdefault(i, "no")

    def share(ids: list[str], table: dict[str, str]) -> dict:
        n = len(ids)
        yes = sum(table[i] == "yes" for i in ids)
        part = sum(table[i] == "partly" for i in ids)
        return {"n": n, "yes": yes, "partly": part,
                "covered": round((yes + 0.5 * part) / n, 3) if n else None}

    funnel = {"all": {"omim_claims": len(cids), "in_papers": share(list(cids), in_findings),
                      "in_entry": share(list(cids), in_entry)}}
    for section in [*gen.SECTIONS, gen.OTHER]:
        ids = [i for i, c in cids.items() if c["section"] == section]
        if ids:
            funnel[section] = {"omim_claims": len(ids), "in_papers": share(ids, in_findings),
                               "in_entry": share(ids, in_entry)}
    matched = {f for fs in support.values() for f in fs}
    # Unmatched findings include methods details and findings about other genes, so their
    # count is an upper bound on new information. The examples put first the findings most
    # likely to be new and relevant: from papers SLIDERS judged to match this disease, about
    # a variant, the phenotype or the inheritance.
    useful = {"VARIANT": 0, "PHENOTYPE": 1, "INHERITANCE": 2, "ONSET": 3, "ANIMAL MODEL": 4}
    unmatched = sorted((k for k in fids if k not in matched),
                       key=lambda k: ({"yes": 0, "partly": 1}.get(paper_match.get(fids[k]["pmid"], ""), 2),
                                      useful.get(fids[k]["category"], 9), int(k[1:])))
    new_by_section = defaultdict(int)
    for k in unmatched:
        new_by_section[fids[k]["section"]] += 1
    lost_in_writing = [i for i in cids if in_findings[i] == "yes" and in_entry[i] == "no"]

    result = {
        "mim": mim, "grader": getattr(llm, "model", model), "omim_claims_source": source,
        "rubric": rubric.model_dump() if rubric else None,
        "sections": [s.model_dump() for s in (sections.sections if sections else [])],
        "claims": {
            "funnel": funnel,
            "per_claim": [{"id": i, **{k: c[k] for k in ("section", "category", "finding")},
                           "in_papers": in_findings[i], "in_entry": in_entry[i],
                           "supporting_pmids": sorted({fids[f]["pmid"] for f in support.get(i, [])})}
                          for i, c in cids.items()],
            "paper_findings": len(fids),
            "paper_findings_matching_no_omim_claim": len(unmatched),
            "unmatched_by_section": dict(new_by_section),
            "unmatched_from_papers_matching_this_disease": sum(paper_match.get(fids[k]["pmid"]) == "yes" for k in unmatched),
            "unmatched_examples": [{"pmid": fids[k]["pmid"], "section": fids[k]["section"], "finding": fids[k]["finding"],
                                    "paper_matches_disease": paper_match.get(fids[k]["pmid"], "")}
                                   for k in unmatched[:15]],
            "in_papers_but_not_in_entry": [cids[i]["finding"] for i in lost_in_writing],
        },
        "usage": llm.total.to_dict() if hasattr(llm, "total") and hasattr(llm.total, "to_dict") else {},
    }
    out = judge_dir / "generated"
    (out / f"{mim}.eval.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out / f"{mim}.eval.md").write_text(render(result), encoding="utf-8")
    return result


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def render(r: dict) -> str:
    c, f = r["claims"], r["claims"]["funnel"]
    lines = [f"# Evaluation of the generated entry for MIM {r['mim']}", "",
             f"Grader: {r['grader']}. OMIM claims from: {r['omim_claims_source']}.", "",
             "## 1. Claim comparison (OMIM claims -> in the papers' findings -> in our entry)", "",
             "| Section | OMIM claims | In the papers | In our entry |", "|---|---|---|---|"]
    for name, row in f.items():
        label = "**All**" if name == "all" else name
        lines.append(f"| {label} | {row['omim_claims']} | {_pct(row['in_papers']['covered'])} "
                     f"({row['in_papers']['yes']} yes, {row['in_papers']['partly']} partly) | "
                     f"{_pct(row['in_entry']['covered'])} ({row['in_entry']['yes']} yes, {row['in_entry']['partly']} partly) |")
    lines += ["", "Covered = (yes + half of partly) / claims.", "",
              f"- Paper findings matching no OMIM claim: {c['paper_findings_matching_no_omim_claim']} of "
              f"{c['paper_findings']}, {c['unmatched_from_papers_matching_this_disease']} of them from papers "
              f"SLIDERS judged to match this disease. This is an upper bound on new information: it also counts "
              f"methods details and findings about other genes. Most likely new, first:"]
    for e in c["unmatched_examples"][:8]:
        lines.append(f"  - [{e['section']}] {e['finding']} (PMID {e['pmid']})")
    if c["in_papers_but_not_in_entry"]:
        lines.append(f"- In the papers but left out of our entry: {len(c['in_papers_but_not_in_entry'])}")
        for t in c["in_papers_but_not_in_entry"][:8]:
            lines.append(f"  - {t}")
    lines += ["", "## 2. Section comparison", "", "| OMIM section | Our section | Similarity (1-5) | Missing | Extra |",
              "|---|---|---|---|---|"]
    for s in r["sections"]:
        lines.append(f"| {s['omim_section']} | {s['generated_section'] or '(none)'} | {s['similarity']} | "
                     f"{'; '.join(s['missing'][:3])} | {'; '.join(s['extra'][:3])} |")
    lines += ["", "## 3. LLM rubric (1-5)", "", "| Criterion | Score | Reason |", "|---|---|---|"]
    for k, v in (r["rubric"] or {}).items():
        lines.append(f"| {k} | {v['score']} | {v['reason']} |")
    if r["rubric"]:
        lines.append(f"| **mean** | **{sum(v['score'] for v in r['rubric'].values()) / len(r['rubric']):.1f}** | |")
    cost = r.get("usage", {}).get("cost_usd")
    if isinstance(cost, (int, float)):
        lines += ["", f"Grading cost: ${cost:.3f}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mims", nargs="+")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--claims", choices=["auto", "sliders", "llm"], default="auto",
                    help="where OMIM's claims come from: SLIDERS on the OMIM entry (auto: if run), or one model call")
    args = ap.parse_args()
    for mim in args.mims:
        if args.claims == "sliders" and omim_claims_from_sliders(mim) is None:
            print(f"{mim}: no SLIDERS run on the OMIM entry; run run_sliders_disease.py {mim} --omim first")
            continue
        try:
            r = asyncio.run(evaluate(mim, args.model, claims_source=args.claims))
        except FileNotFoundError as e:
            print(f"{mim}: {e}")
            continue
        a = r["claims"]["funnel"]["all"]
        rub = r["rubric"] or {}
        print(f"{mim}: {a['omim_claims']} OMIM claims ({r['omim_claims_source']}); "
              f"in the papers {_pct(a['in_papers']['covered'])}, in our entry {_pct(a['in_entry']['covered'])}; "
              f"rubric mean {sum(v['score'] for v in rub.values()) / max(1, len(rub)):.1f}; "
              f"{r['claims']['paper_findings_matching_no_omim_claim']} paper findings match no OMIM claim")
        print(f"  -> {(JUDGE / 'generated' / f'{mim}.eval.md').relative_to(REPO)}")


if __name__ == "__main__":
    main()
