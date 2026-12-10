"""Pick the papers each disease's entry is generated from.

Diseases: the evaluation set, data/omim/evaluation/<MIM>.json (one file per disease).
Input: the LLM judge's kept papers (relevant.json) for the screening evaluation run.
Some diseases have 100+ kept papers, too many to extract from and too broad (CMD3C's
are mostly about a sibling disorder of the same gene), so each disease gets at most
CAP papers:

  - a disease with CAP or fewer kept papers keeps all of them;
  - otherwise up to QUOTA[category] papers per category (patients, cause, review), and
    any slots left go to the best remaining papers of any category.

Within a category, papers rank by: in SHELDON's final answer first, then the judge's
confidence (high, medium, low), then year. Patient and cause papers go oldest first, so
the founding reports (the first patients, the paper that linked the gene) come before
later follow-ups: an entry's History and Molecular Genetics sections are built on them.
Reviews go newest first, so the overview is current. `in_omim_list` is never used: it comes
from the answer key, and choosing by it would leak OMIM's reference list into the entry.

    python3 scripts/select_papers.py              # print the selection for every disease
    python3 scripts/select_papers.py 621600       # one disease
    python3 scripts/select_papers.py --write      # also save <judge>/selected/<MIM>.json

Needs nothing but the judge's output: no network, no model calls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent          # auto-generate-omim-entries/
EVALUATION = REPO / "data" / "omim" / "evaluation"     # the rare diseases: one <MIM>.json each
JUDGE = (REPO / "runs/evaluation/screening/omim__sheldon__eval__omim-eval-skill-screening-all__4967b7fcc6"
         / "judge/gpt-5.4-min")
OUT = JUDGE / "selected"

CAP = 25
QUOTA = {"patients": 10, "cause": 8, "review": 5}
CONFIDENCE = {"high": 0, "medium": 1, "low": 2}
CATEGORY = {"patients": 0, "cause": 1, "review": 2}


def _year(p: dict) -> int:
    y = str(p.get("year") or "")[:4]
    return int(y) if y.isdigit() else 0


def rank(p: dict) -> tuple:
    """Lower is better: in the final answer, then confidence, then year (oldest first
    for patient and cause papers, newest first for reviews)."""
    year = -_year(p) if p.get("category") == "review" else _year(p)
    return (not p.get("in_final_answer"), CONFIDENCE.get(p.get("confidence"), 3), year, str(p["pmid"]))


def select(papers: list[dict], cap: int = CAP, quota: dict[str, int] = QUOTA) -> list[dict]:
    """The papers to generate from, best first. Each gets a `why_selected`."""
    if len(papers) <= cap:
        return [dict(p, why_selected="all kept papers") for p in sorted(papers, key=rank)]
    chosen: list[dict] = []
    for cat, n in quota.items():
        group = sorted((p for p in papers if p.get("category") == cat), key=rank)
        chosen += [dict(p, why_selected=f"top {n} {cat}") for p in group[:n]]
    taken = {p["pmid"] for p in chosen}
    rest = sorted((p for p in papers if p["pmid"] not in taken),
                  key=lambda p: (rank(p)[0], rank(p)[1], CATEGORY.get(p.get("category"), 3), rank(p)[2]))
    chosen += [dict(p, why_selected="next best, any category") for p in rest[: max(0, cap - len(chosen))]]
    return sorted(chosen, key=lambda p: (CATEGORY.get(p.get("category"), 3), rank(p)))


def load_judge(judge_dir: Path = JUDGE) -> dict[str, dict]:
    return json.loads((judge_dir / "relevant.json").read_text(encoding="utf-8"))


def evaluation_diseases() -> list[str]:
    """The MIM numbers of the evaluation set, from data/omim/evaluation/."""
    return sorted(p.stem for p in EVALUATION.glob("*.json"))


def selection(mim: str, judge_dir: Path = JUDGE) -> dict:
    """One disease: its details (from data/omim/evaluation), how many papers the judge
    kept, and the selected ones. A disease the judge kept nothing for gets none."""
    inp = json.loads((EVALUATION / f"{mim}.json").read_text(encoding="utf-8"))["test"][0]["input"]
    kept = load_judge(judge_dir).get(mim, {}).get("papers", [])
    return {"mim": mim, "disease": inp["disease"], "symbol": inp["symbol"], "gene": inp["gene"],
            "n_kept_by_judge": len(kept), "papers": select(kept)}


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mims = args or evaluation_diseases()
    total = 0
    for mim in mims:
        s = selection(mim)
        total += len(s["papers"])
        cats = {c: sum(p["category"] == c for p in s["papers"]) for c in QUOTA}
        fin = sum(bool(p.get("in_final_answer")) for p in s["papers"])
        print(f"\n{mim} {s['symbol']} ({s['gene']}): {len(s['papers'])} of {s['n_kept_by_judge']} kept papers"
              f"  [{cats['patients']} patients, {cats['cause']} cause, {cats['review']} review;"
              f" {fin} in SHELDON's final answer]")
        for p in s["papers"]:
            flag = "*" if p.get("in_final_answer") else " "
            print(f"  {flag} {p['pmid']:>9} {p.get('year', ''):>4} {p['category']:<8} {p['confidence']:<6} {p['title'][:80]}")
        if "--write" in sys.argv:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / f"{mim}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(f"\n{total} papers selected across {len(mims)} diseases (* = in SHELDON's final answer)")
    if "--write" in sys.argv:
        print(f"saved to {OUT.relative_to(REPO)}/<MIM>.json")


if __name__ == "__main__":
    main()
