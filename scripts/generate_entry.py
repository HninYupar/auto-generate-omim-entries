"""Write an OMIM-style entry for one disease from the findings SLIDERS extracted.

    retrieval (SHELDON) -> judge (relevant.json) -> select_papers.py -> build_docs.py
      -> run_sliders_disease.py (Finding table) -> generate_entry.py (this)

Reads, for disease <MIM>:
    data/omim/evaluation/<MIM>.json            the disease: name, symbol, gene
    <judge>/selected/<MIM>.json                 the papers selected: title, year, journal
    <judge>/sliders/<MIM>/intermediate_tables/Finding/05_final_table.csv
                                                one row per finding: pmid, category, finding, quote
    <judge>/sliders/<MIM>/intermediate_tables/Paper/05_final_table.csv   (if present)
                                                one row per paper: does it match this disease?

Each finding goes to an OMIM section by its SLIDERS category (SECTIONS below). One
model call writes the entry from those findings only, citing in OMIM's style: author and
year in the text ("Scotto di Carlo et al. (2020) reported..." or "(Wei et al., 2021)").
Each citation also carries a hidden PMID tag, [[31991009]], which the check reads and
then removes: cited sources that were not in the input (should be none), sentences with
no source, and a named author whose paper the sentence does not tag. The reference list
is built here in OMIM's format from PubMed's records (authors, journal, volume, pages),
never written by the model. Citation records are fetched once from PubMed and saved to
<judge>/selected/<MIM>.citations.json.

Writes <judge>/generated/<MIM>.md (the entry, then the check) and <MIM>.json (the check,
the model, the cost). Nothing from OMIM's own entry or reference list is read.

Run with SHELDON's environment (it uses SHELDON's model client and .env):

    cd ~/Documents/CS224V/final_project/auto-generate-omim-entries
    .venv/bin/python scripts/generate_entry.py 621600
    .venv/bin/python scripts/generate_entry.py 621600 --dry-run     # show the prompt, call no model
    .venv/bin/python scripts/generate_entry.py 621600 --model gpt-5.4-mini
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

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_papers import EVALUATION, JUDGE  # noqa: E402

DEFAULT_MODEL = "gpt-5.6-terra"

#: SLIDERS finding category -> OMIM section. The order here is the entry's order.
SECTIONS: dict[str, list[str]] = {
    "Clinical Features": ["PHENOTYPE", "ONSET", "IMAGING", "PROGNOSIS"],
    "Inheritance": ["INHERITANCE"],
    "Molecular Genetics": ["VARIANT"],
    "Pathogenesis": ["MECHANISM", "FUNCTIONAL"],
    "Animal Model": ["ANIMAL MODEL"],
    "Clinical Management": ["TREATMENT"],
}
OTHER = "Other findings"
#: Finding categories about the gene's biology rather than about patients: kept even from a
#: paper SLIDERS says reports no patients matching this disease.
GENE_LEVEL = {"MECHANISM", "ANIMAL MODEL", "FUNCTIONAL"}
MAX_FINDINGS_PER_SECTION = 150
QUOTE_CHARS = 220

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def _pages(pgn: str) -> str:
    """PubMed's abbreviated pages (1387-98) written out as OMIM does (1387-1398)."""
    m = re.fullmatch(r"(\d+)-(\d+)", pgn or "")
    if m and len(m.group(2)) < len(m.group(1)):
        a, b = m.groups()
        return f"{a}-{a[: len(a) - len(b)]}{b}"
    return pgn or ""


def _initials(ini: str) -> str:
    return " ".join(f"{c}." for c in (ini or "") if c.isalpha())


def fetch_citations(pmids: list[str]) -> dict[str, dict]:
    """PMID -> {authors: [(last, initials)], year, journal, volume, pages, title} from PubMed."""
    import urllib.parse  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415
    import xml.etree.ElementTree as ET  # noqa: PLC0415

    def t(node) -> str:
        return "".join(node.itertext()).strip() if node is not None else ""

    out: dict[str, dict] = {}
    for i in range(0, len(pmids), 100):
        q = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids[i:i + 100]), "retmode": "xml",
                                    "tool": "rare-disease-cs224v"})
        with urllib.request.urlopen(f"{EUTILS}?{q}", timeout=60) as r:
            root = ET.fromstring(r.read())
        for art in root.iter("PubmedArticle"):
            cit, a = art.find("MedlineCitation"), art.find("MedlineCitation/Article")
            authors = []
            for au in a.findall("AuthorList/Author"):
                if au.find("LastName") is not None:
                    authors.append([t(au.find("LastName")), t(au.find("Initials"))])
                elif au.find("CollectiveName") is not None:
                    authors.append([t(au.find("CollectiveName")), ""])
            pub = a.find("Journal/JournalIssue/PubDate")
            year = t(pub.find("Year")) if pub is not None else ""
            year = year or (t(pub.find("MedlineDate"))[:4] if pub is not None else "") or t(a.find("ArticleDate/Year"))
            out[t(cit.find("PMID"))] = {
                "authors": authors, "year": year,
                "journal": t(a.find("Journal/ISOAbbreviation")) or t(a.find("Journal/Title")),
                "volume": t(a.find("Journal/JournalIssue/Volume")),
                "pages": _pages(t(a.find("Pagination/MedlinePgn"))),
                "title": t(a.find("ArticleTitle")),
            }
    return out


def _offline_citations(pmids: list[str], papers: dict, judge_dir: Path) -> dict[str, dict]:
    """Without PubMed: first authors from the run's own retrieval records, the rest from the selection."""
    first: dict[str, str] = {}
    for f in judge_dir.parent.parent.glob("retrievals/*/*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for r in (data.get("evidence") or []) if isinstance(data, dict) else []:
            if isinstance(r, dict) and str(r.get("pmid")) in pmids and r.get("first_author"):
                first.setdefault(str(r["pmid"]), str(r["first_author"]))
    out = {}
    for p in pmids:
        m, fa = papers.get(p, {}), first.get(p, "")
        last, _, ini = fa.rpartition(" ") if " " in fa else (fa, "", "")
        out[p] = {"authors": [[last or "Anonymous", ini]], "authors_incomplete": True, "year": str(m.get("year", "")),
                  "journal": m.get("journal", ""), "volume": "", "pages": "", "title": m.get("title", "")}
    return out


def _letters(k: int) -> str:
    """0 -> a, 25 -> z, 26 -> aa: the suffix telling apart same-author, same-year papers."""
    out = ""
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        out = chr(97 + r) + out
    return out


def citations(mim: str, pmids: list[str], papers: dict, judge_dir: Path = JUDGE) -> dict[str, dict]:
    """Citation records for the cited papers, with their OMIM-style in-text labels."""
    cache = judge_dir / "selected" / f"{mim}.citations.json"
    recs: dict[str, dict] = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    missing = [p for p in pmids if p not in recs]
    if missing:
        try:
            recs.update(fetch_citations(missing))
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(recs, indent=1), encoding="utf-8")
        except Exception as e:  # noqa: BLE001 - offline: fall back, and say so
            print(f"  (PubMed unreachable for citation details: {type(e).__name__}; using first authors from the run)")
            recs.update(_offline_citations(missing, papers, judge_dir))
    for p in pmids:
        recs.setdefault(p, {"authors": [["Anonymous", ""]], "year": "", "journal": "", "volume": "", "pages": "", "title": ""})
    # labels: Smith (2020), Smith and Jones (2020), Smith et al. (2020); a/b where two would collide
    base = {}
    for p in pmids:
        au = recs[p]["authors"]
        names = [x[0] for x in au]
        if len(names) >= 3 or recs[p].get("authors_incomplete"):
            who = f"{names[0]} et al."
        elif len(names) == 2:
            who = f"{names[0]} and {names[1]}"
        else:
            who = names[0] if names else "Anonymous"
        base[p] = (who, recs[p].get("year") or "n.d.")
    groups = defaultdict(list)
    for p in sorted(pmids):
        groups[base[p]].append(p)
    for (who, year), ps in groups.items():
        for k, p in enumerate(ps):
            y = year + (_letters(k) if len(ps) > 1 else "")
            recs[p]["cite"] = f"{who} ({y})"          # narrative
            recs[p]["cite_paren"] = f"{who}, {y}"     # inside parentheses
    return {p: recs[p] for p in pmids}


def omim_reference(p: str, c: dict) -> str:
    """One reference in OMIM's format."""
    au = c.get("authors") or []
    names = ", ".join(f"{last}, {_initials(ini)}".rstrip(", ") if ini else last for last, ini in au)
    if c.get("authors_incomplete"):
        names += ", et al"
    title = (c.get("title") or "").rstrip(".")
    vol = f"{c['volume']}: {c['pages']}, " if c.get("volume") and c.get("pages") else (f"{c['volume']}, " if c.get("volume") else "")
    return f"{names.rstrip('.')}. {title}. {c.get('journal', '')} {vol}{c.get('year', '')}. [PubMed: {p}]".replace("  ", " ")


SYSTEM = """You write entries for OMIM (Online Mendelian Inheritance in Man) about one rare genetic disease.

You are given the disease, the papers it is written from (each with how to cite it), and findings extracted from those papers, grouped by section. Each finding carries the PMID of its paper and the quote it was taken from.

Write the entry in OMIM's style: plain, precise, third person, past tense for what papers reported. Cite as OMIM does, by author and year, using the paper's citation exactly as given:
- narrative: "Scotto di Carlo et al. (2020) reported a 4-generation family in which ..."
- parenthetical: "... resistant to bisphosphonates (Wei et al., 2021; Merlotti et al., 2020)." and in the Description "(summary by Wei et al., 2021)".
Prefer specific facts: numbers of patients and families, variants, inheritance, ages, features.

Rules:
- Use ONLY the findings given. Add nothing from memory, even if you know the disease.
- Right after every citation, add the paper's PMID tag in double brackets: "Scotto di Carlo et al. (2020) [[31991009]] reported ..." or "(Wei et al., 2021 [[33599011]]; Merlotti et al., 2020 [[32392277]])". The tags are removed before anyone reads the entry; they are how the sources are checked.
- Every sentence must carry at least one PMID tag. A sentence that continues describing the same study need not repeat the author, but must repeat its tag, e.g. "The proband also had hearing loss [[31991009]]."
- Cite only papers listed under Papers, with their citation exactly as given.
- Write only about THIS disease and this gene's role in it. Skip findings about other genes, other diseases, or cohorts in which this gene is only one of many, unless they say something specific about this disease.
- When findings disagree, say so and cite both.
- Sections, as Markdown headings in this order: ## Description (2-4 sentences summarizing the disease, ending with a "(summary by ...)" citation), then ## Clinical Features, ## Inheritance, ## Molecular Genetics, ## Pathogenesis, ## Animal Model, ## Clinical Management, ## History (who first reported the disease or linked the gene, and when, using the paper years given).
- Leave out a section entirely if no finding supports it. Do not write a reference list."""


def _digits(x: str) -> str:
    return re.sub(r"\D", "", str(x or ""))


def section_of(category: str) -> str:
    c = (category or "").strip().upper()
    return next((s for s, cats in SECTIONS.items() if c in cats), OTHER)


def _quote(raw: str) -> str:
    """SLIDERS stores quotes as a printed list of strings; keep the text, shortened."""
    parts = re.findall(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"", raw or "")
    text = " ... ".join(a or b for a, b in parts) if parts else (raw or "")
    text = " ".join(text.split())
    return text[:QUOTE_CHARS] + ("..." if len(text) > QUOTE_CHARS else "")


def load_inputs(mim: str, judge_dir: Path = JUDGE) -> dict:
    disease = json.loads((EVALUATION / f"{mim}.json").read_text(encoding="utf-8"))["test"][0]["input"]
    sel_path = judge_dir / "selected" / f"{mim}.json"
    papers = {}
    if sel_path.exists():
        for p in json.loads(sel_path.read_text(encoding="utf-8"))["papers"]:
            papers[str(p["pmid"])] = p
    tables = judge_dir / "sliders" / mim / "intermediate_tables"
    fpath = tables / "Finding" / "05_final_table.csv"
    if not fpath.exists():
        raise FileNotFoundError(f"no SLIDERS findings at {fpath}: run scripts/run_sliders_disease.py {mim} first")
    match: dict[str, str] = {}
    ppath = tables / "Paper" / "05_final_table.csv"
    if ppath.exists():
        for r in csv.DictReader(ppath.open(encoding="utf-8")):
            pm = _digits(r.get("pmid"))
            verdict = (r.get("matches_target_disease") or "").strip().lower()
            # a paper SLIDERS read over several chunks can have rows that disagree; any yes/partly wins
            if pm and (match.get(pm) not in ("yes", "partly")):
                match[pm] = verdict
    findings, dropped = [], defaultdict(int)
    for r in csv.DictReader(fpath.open(encoding="utf-8")):
        pm, text = _digits(r.get("pmid")), " ".join((r.get("finding") or "").split())
        if not pm or not text:
            dropped["no PMID or no text"] += 1
            continue
        if papers and pm not in papers:
            dropped["paper not selected (e.g. OMIM text)"] += 1
            continue
        category = (r.get("category") or "").strip().upper()
        # SLIDERS' "matches the disease" is about the patients a paper reports. A paper with no
        # matching patients (an animal or cell study of the gene) still bears on mechanism and
        # animal models, so only its patient findings are left out.
        if match.get(pm) == "no" and category not in GENE_LEVEL:
            dropped["patient finding from a paper whose patients do not match (SLIDERS Paper table)"] += 1
            continue
        findings.append({
            "pmid": pm, "category": (r.get("category") or "").strip().upper(),
            "section": section_of(r.get("category")), "finding": text,
            "n": (r.get("n_patients_with_finding") or "").strip(),
            "inheritance": (r.get("patient_inheritance") or "").strip(),
            "quote": _quote(r.get("finding_quote") or ""),
        })
    seen, unique = set(), []
    for f in findings:  # SLIDERS can repeat a finding across chunks
        key = (f["pmid"], f["finding"].lower())
        if key not in seen:
            seen.add(key)
            unique.append(f)
    if len(unique) < len(findings):
        dropped["duplicate"] += len(findings) - len(unique)
    return {"mim": mim, "disease": disease, "papers": papers, "findings": unique, "dropped": dict(dropped),
            "match": match}


def render_prompt(inp: dict) -> str:
    d, papers = inp["disease"], inp["papers"]
    used = sorted({f["pmid"] for f in inp["findings"]},
                  key=lambda p: (str(papers.get(p, {}).get("year", "9999")), p))
    lines = [f"Disease: {d['disease']}", f"Symbol: {d['symbol']}",
             f"Phenotype MIM number: {inp['mim']}", f"Gene: {d['gene']}", "", "## Papers", ""]
    cites = inp.get("cites", {})
    for p in used:
        m, c = papers.get(p, {}), cites.get(p, {})
        how = f" | cite as: {c['cite']} / ({c['cite_paren']})" if c.get("cite") else ""
        lines.append(f"- PMID {p}{how} | {m.get('year', '?')} | {m.get('title', '')} {m.get('journal', '')}".rstrip())
    by_section = defaultdict(list)
    for f in inp["findings"]:
        by_section[f["section"]].append(f)
    k = 0
    for section in [*SECTIONS, OTHER]:
        all_fs = by_section.get(section, [])
        if len(all_fs) > MAX_FINDINGS_PER_SECTION:
            print(f"  ! {section}: {len(all_fs)} findings, only the first {MAX_FINDINGS_PER_SECTION} sent to the model")
        fs = all_fs[:MAX_FINDINGS_PER_SECTION]
        if not fs:
            continue
        lines += ["", f"## Findings for: {section}", ""]
        for f in fs:
            k += 1
            extra = "; ".join(x for x in (f"n={f['n']}" if f["n"] else "",
                                         f"inheritance: {f['inheritance']}" if f["inheritance"] else "") if x)
            lines.append(f"[F{k}] PMID {f['pmid']} | {f['category'].lower()} | {f['finding']}"
                         + (f" ({extra})" if extra else "")
                         + (f" | quote: \"{f['quote']}\"" if f["quote"] else ""))
    lines += ["", "Write the entry now, following the rules."]
    return "\n".join(lines)


TAG = re.compile(r"\[\[\s*([\d][\d;,\s]*)\]\]")


def _tagged(text: str) -> list[str]:
    return [p for g in TAG.findall(text) for p in re.findall(r"\d{5,9}", g)]


def strip_tags(text: str) -> str:
    """The entry as readers see it: PMID tags removed, spacing tidied."""
    out = TAG.sub("", text)
    out = re.sub(r"[ \t]+([.,;)])", r"\1", out)
    out = re.sub(r"\(\s*;", "(", out)
    return re.sub(r"[ \t]{2,}", " ", out)


def _sentences(entry: str) -> list[str]:
    """Split into sentences, not at "et al." or other abbreviations inside a citation."""
    body = [ln for ln in entry.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    out = []
    for ln in body:
        safe = re.sub(r"\b(et al|e\.g|i\.e|vs|approx|Fig|no)\.", lambda m: m.group(0).replace(".", "\x00"), ln)
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", safe):
            s = s.replace("\x00", ".").strip()
            if len(s) > 25:
                out.append(s)
    return out


def check(entry: str, inp: dict) -> dict:
    """On the tagged entry: sources not in the input, sentences without a source, and named
    authors whose paper the sentence does not tag."""
    allowed = {f["pmid"] for f in inp["findings"]}
    cites = inp.get("cites", {})
    cited = _tagged(entry)
    sentences = _sentences(entry)
    untagged = [strip_tags(s) for s in sentences if not _tagged(s)]
    mismatched = []
    for s in sentences:
        tags = set(_tagged(s))
        for p, c in cites.items():
            shown = c.get("cite", "\0") in s or c.get("cite_paren", "\0") in s
            if shown and p not in tags:
                mismatched.append(f"{c['cite']} named without its tag: \"{strip_tags(s)[:120]}\"")
    return {
        "sections": re.findall(r"(?m)^##\s+(.+?)\s*$", entry),
        "n_sentences": len(sentences),
        "n_citations": len(cited),
        "pmids_cited": sorted(set(cited)),
        "invented_pmids": sorted(set(cited) - allowed),
        "uncited_sentences": untagged,
        "author_tag_mismatches": mismatched,
        "papers_with_findings": len(allowed),
        "papers_never_cited": sorted(allowed - set(cited)),
    }


def references(inp: dict, pmids: list[str]) -> str:
    """OMIM-style reference list: alphabetical by first author, each ending [PubMed: ...].
    A cited PMID that was not among the input papers is listed apart, flagged."""
    allowed, cites = {f["pmid"] for f in inp["findings"]}, inp.get("cites", {})
    real = [p for p in pmids if p in allowed]
    real.sort(key=lambda p: (" ".join(x[0] for x in (cites.get(p, {}).get("authors") or [["~"]])).lower(),
                             str(cites.get(p, {}).get("year", ""))))
    out = ["## References", ""]
    for p in real:
        out += [omim_reference(p, cites.get(p, {"authors": [], "title": inp["papers"].get(p, {}).get("title", "")})), ""]
    invented = [p for p in pmids if p not in allowed]
    if invented:
        out += ["**Cited but NOT among the input papers (likely invented; check before using):** "
                + ", ".join(f"PubMed {p}" for p in invented)]
    return "\n".join(out).rstrip()


def render_report(inp: dict, entry: str, chk: dict, model: str) -> str:
    d = inp["disease"]
    head = [f"# {d['disease']} ({d['symbol']}), MIM {inp['mim']}", "",
            f"*Generated by {model} from {len(inp['findings'])} findings that SLIDERS extracted from "
            f"{chk['papers_with_findings']} papers (selected from the LLM judge's kept papers). "
            f"Every sentence is tied to a cited paper; see the check below.*", ""]
    tail = ["", "---", "", "## Citation check", "",
            f"- Sentences: {chk['n_sentences']}, citations: {chk['n_citations']}",
            f"- Cited sources not among the input papers (invented): {len(chk['invented_pmids'])}"
            + (f" -> {', '.join(chk['invented_pmids'])}" if chk["invented_pmids"] else ""),
            f"- Sentences with no source: {len(chk['uncited_sentences'])}",
            f"- Papers with findings that were never cited: {len(chk['papers_never_cited'])} of "
            f"{chk['papers_with_findings']}"]
    for s in chk["uncited_sentences"][:10]:
        tail.append(f"  - uncited: \"{s[:160]}\"")
    if chk["author_tag_mismatches"]:
        tail.append(f"- Authors named without their source tag: {len(chk['author_tag_mismatches'])}")
        tail += [f"  - {m}" for m in chk["author_tag_mismatches"][:10]]
    return "\n".join(head) + "\n" + strip_tags(entry).strip() + "\n\n" + references(inp, chk["pmids_cited"]) + "\n" + "\n".join(tail) + "\n"


async def generate(mim: str, model: str, judge_dir: Path = JUDGE, llm=None, dry_run: bool = False) -> dict:
    inp = load_inputs(mim, judge_dir)
    inp["cites"] = citations(mim, sorted({f["pmid"] for f in inp["findings"]}), inp["papers"], judge_dir)
    prompt = render_prompt(inp)
    by_section = defaultdict(int)
    for f in inp["findings"]:
        by_section[f["section"]] += 1
    print(f"{mim} {inp['disease']['symbol']}: {len(inp['findings'])} findings from "
          f"{len({f['pmid'] for f in inp['findings']})} papers; by section {dict(by_section)}")
    if inp["dropped"]:
        print(f"  left out: {inp['dropped']}")
    if dry_run:
        print("\n" + SYSTEM + "\n\n" + prompt)
        print(f"\n(dry run: {len(SYSTEM) + len(prompt):,} characters, about {(len(SYSTEM) + len(prompt)) // 4:,} tokens in)")
        return {"dry_run": True}
    own = llm is None
    if own:
        from sheldon.core.cache import DiskCache  # noqa: PLC0415
        from sheldon.core.io import load_dotenv  # noqa: PLC0415
        from sheldon.core.llm import LLM  # noqa: PLC0415

        load_dotenv()
        llm = LLM(model=model, thinking=False, cache=DiskCache(enabled=True))
    try:
        res = await llm.complete(prompt, system=SYSTEM, thinking=False, max_tokens=6000, tag="generate_entry")
    finally:
        if own:
            await llm.aclose()
    entry = res.text or ""
    chk = check(entry, inp)
    out = judge_dir / "generated"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{mim}.md").write_text(render_report(inp, entry, chk, llm.model), encoding="utf-8")
    record = {"mim": mim, "model": llm.model, "entry_with_tags": entry, "usage": res.usage.to_dict() if hasattr(res.usage, "to_dict") else {},
              "n_findings": len(inp["findings"]), "findings_by_section": dict(by_section),
              "left_out": inp["dropped"], "check": chk}
    (out / f"{mim}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    cost = record["usage"].get("cost_usd")
    print(f"  wrote {(out / f'{mim}.md').relative_to(REPO)}"
          + (f"  (${cost:.3f})" if isinstance(cost, (int, float)) else ""))
    print(f"  check: {chk['n_sentences']} sentences, {len(chk['invented_pmids'])} invented PMIDs, "
          f"{len(chk['uncited_sentences'])} sentences without a source, "
          f"{len(chk['author_tag_mismatches'])} author/tag mismatches, {len(chk['papers_never_cited'])} of "
          f"{chk['papers_with_findings']} papers never cited")
    return record


def recheck(mim: str, judge_dir: Path = JUDGE) -> dict:
    """Redo the citation check and rewrite <MIM>.md from the tagged entry saved in <MIM>.json."""
    path = judge_dir / "generated" / f"{mim}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    inp = load_inputs(mim, judge_dir)
    inp["cites"] = citations(mim, sorted({f["pmid"] for f in inp["findings"]}), inp["papers"], judge_dir)
    chk = check(record["entry_with_tags"], inp)
    record["check"] = chk
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    (judge_dir / "generated" / f"{mim}.md").write_text(
        render_report(inp, record["entry_with_tags"], chk, record["model"]), encoding="utf-8")
    print(f"{mim}: rechecked: {chk['n_sentences']} sentences, {len(chk['invented_pmids'])} invented, "
          f"{len(chk['uncited_sentences'])} without a source, {len(chk['author_tag_mismatches'])} author/tag mismatches")
    return chk


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mims", nargs="+", help="MIM number(s) of the disease(s)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dry-run", action="store_true", help="print the prompt; call no model")
    ap.add_argument("--recheck", action="store_true",
                    help="redo the check and the report from the saved entry; call no model")
    args = ap.parse_args()
    for mim in args.mims:
        if args.recheck:
            recheck(mim)
            continue
        try:
            asyncio.run(generate(mim, args.model, dry_run=args.dry_run))
        except FileNotFoundError as e:
            print(f"{mim}: {e}")


if __name__ == "__main__":
    main()
