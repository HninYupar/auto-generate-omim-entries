"""Build the SLIDERS input folder for one disease.

The papers are the ones `select_papers.py` picks from the LLM judge's kept papers
for the screening evaluation run (at most 25 per disease). OMIM's reference list is
NOT added: it is the answer key, and the generated entry must come only from what
SHELDON retrieved and the judge kept. Each paper becomes one Markdown file (or your
PDF). Why a paper was selected, and whether OMIM cites it (for reporting only), go
to a separate sources.csv, NOT into the documents.

Full text, first that works for each paper:
  1. your PDF at data/pdfs/<MIM>/<PMID>.pdf (SLIDERS converts PDFs itself)
  2. PubMed Central's open-access full text (sections, tables, figure captions)
  3. Europe PMC's full text (also has author manuscripts PMC's service does not give)
  4. a legal open-access PDF found through Unpaywall (publisher OA, repository,
     preprint), saved to data/pdfs/<MIM>/oa/ and used only if it has real text
  5. otherwise the abstract, and the paper goes on data/sliders_docs/<MIM>_to_download.md
     with a Stanford library link: download those by hand, save them as in (1), rerun.
Steps 3 and 4 only ever fetch legal open-access copies. Nothing here signs in to a
library or publisher: institutional access is for downloading by hand.
Unpaywall asks for an email address: set UNPAYWALL_EMAIL (default: the team's).

Run on your Mac (it needs internet). Use SLIDERS' environment so PDFs can be
checked for image-only pages:

    cd ~/Documents/CS224V/final_project/auto-generate-omim-entries/sliders
    uv run python ../scripts/build_docs.py 621600

(Plain `python3 scripts/build_docs.py 621600` from auto-generate-omim-entries/ also works,
but then image-only PDFs cannot be detected.) Options:

    ... build_docs.py 621600              # your PDFs, then PMC, then abstract
    ... build_docs.py 621600 --no-pmc     # your PDFs, else abstract (no PMC, no OA search)
    ... build_docs.py 621600 --no-oa      # your PDFs, then PMC, else abstract
    ... build_docs.py 621600 --abstracts  # abstracts only (cheapest SLIDERS run)
    ... build_docs.py 621600 --with-omim  # also add the OMIM entry text, if pasted
                                          # (analysis only: never for generation)

Writes:
    data/sliders_docs/<MIM>/pmid_<PMID>.md   one per paper (or pmid_<PMID>.pdf)
    data/sliders_docs/<MIM>/omim_<MIM>.md    only with --with-omim and if
        data/omim_text/<MIM>.md exists (paste the OMIM entry there)
    data/sliders_docs/<MIM>_sources.csv
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_papers import selection  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent          # auto-generate-omim-entries/
SHELDON = ROOT
OUT_ROOT = ROOT / "data" / "sliders_docs"              # gitignored: full texts and PDFs are not ours to share
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def text(node) -> str:
    return "".join(node.itertext()).strip() if node is not None else ""


def fetch(pmids: list[str]) -> dict[str, dict]:
    """PMIDs -> {title, authors, year, journal, pubtype, abstract} from PubMed."""
    out: dict[str, dict] = {}
    for i in range(0, len(pmids), 50):
        params = {"db": "pubmed", "id": ",".join(pmids[i : i + 50]), "retmode": "xml", "tool": "rare-disease-cs224v"}
        if os.environ.get("NCBI_API_KEY"):
            params["api_key"] = os.environ["NCBI_API_KEY"]
        with urllib.request.urlopen(EUTILS + "?" + urllib.parse.urlencode(params), timeout=60) as r:
            root = ET.fromstring(r.read())
        for art in root.iter("PubmedArticle"):
            cit = art.find("MedlineCitation")
            a = cit.find("Article")
            pmid = text(cit.find("PMID"))
            abstract = "\n\n".join(
                (f"**{p.get('Label')}.** " if p.get("Label") else "") + text(p)
                for p in a.findall("Abstract/AbstractText")
            )
            authors = [
                f"{text(au.find('LastName'))} {text(au.find('Initials'))}".strip() or text(au.find("CollectiveName"))
                for au in a.findall("AuthorList/Author")
            ]
            year = text(a.find("Journal/JournalIssue/PubDate/Year")) or text(
                a.find("Journal/JournalIssue/PubDate/MedlineDate")
            )[:4]
            doi = next((text(i) for i in art.findall("PubmedData/ArticleIdList/ArticleId")
                        if i.get("IdType") == "doi"), "") or next(
                (text(e) for e in a.findall("ELocationID") if e.get("EIdType") == "doi"), "")
            out[pmid] = {
                "doi": doi,
                "title": text(a.find("ArticleTitle")),
                "authors": authors,
                "year": year,
                "journal": text(a.find("Journal/Title")),
                "pubtype": [text(p) for p in a.findall("PublicationTypeList/PublicationType")],
                "abstract": abstract,
            }
        time.sleep(0.4)  # PubMed allows 3 requests/s without a key
    return out


IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"


def pmcids(pmids: list[str]) -> dict[str, str]:
    """PMID -> PMCID, for papers that are in PubMed Central."""
    out: dict[str, str] = {}
    for i in range(0, len(pmids), 100):
        params = {"ids": ",".join(pmids[i : i + 100]), "format": "json", "tool": "rare-disease-cs224v"}
        with urllib.request.urlopen(IDCONV + "?" + urllib.parse.urlencode(params), timeout=60) as r:
            data = json.loads(r.read())
        for rec in data.get("records", []):
            if rec.get("pmcid") and rec.get("pmid"):
                out[str(rec["pmid"])] = rec["pmcid"]
        time.sleep(0.4)
    return out


def _md_table(tw) -> str:
    """A JATS <table-wrap> as caption + Markdown table (best effort)."""
    cap = text(tw.find("caption"))
    label = text(tw.find("label"))
    rows = []
    for tr in tw.iter("tr"):
        cells = [" ".join(text(c).split()).replace("|", "/") for c in tr if c.tag in ("td", "th")]
        if cells:
            rows.append(cells)
    lines = [f"**{label} {cap}**".strip(), ""]
    if rows:
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width - len(r)) for r in rows]
        lines.append("| " + " | ".join(rows[0]) + " |")
        lines.append("|" + "---|" * width)
        lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _sec_md(sec, level: int) -> list[str]:
    out = []
    title = text(sec.find("title"))
    if title:
        out.append("#" * min(level, 6) + " " + title)
    for child in sec:
        if child.tag == "p":
            out.append(" ".join(text(child).split()))
        elif child.tag == "sec":
            out += _sec_md(child, level + 1)
        elif child.tag == "table-wrap":
            out.append(_md_table(child))
        elif child.tag == "fig":
            out.append(f"*{text(child.find('label'))} {' '.join(text(child.find('caption')).split())}*")
        elif child.tag in ("list",):
            out += ["- " + " ".join(text(li).split()) for li in child.iter("list-item")]
    return out


def jats_to_md(root) -> str | None:
    """A JATS article (PMC or Europe PMC full text) as Markdown, or None if it has no body."""
    body = root.find("body") if root.tag == "article" else root.find(".//article/body")
    if body is None or not len(body):
        return None  # indexed, but the publisher does not allow the full text
    parts = []
    for child in body:
        if child.tag == "sec":
            parts += _sec_md(child, 2)
        elif child.tag == "p":
            parts.append(" ".join(text(child).split()))
        elif child.tag == "table-wrap":
            parts.append(_md_table(child))
    # tables and figures kept in a floats group at the end of some articles
    for fg in root.iter("floats-group"):
        for tw in fg.iter("table-wrap"):
            parts.append(_md_table(tw))
        for fig in fg.iter("fig"):
            parts.append(f"*{text(fig.find('label'))} {' '.join(text(fig.find('caption')).split())}*")
    supp = [
        f"- {text(s.find('label'))} {' '.join(text(s.find('caption')).split())}".rstrip()
        for s in root.iter("supplementary-material")
    ]
    if supp:
        parts.append("## Supplementary material (files not included)")
        parts += supp
    return "\n\n".join(p for p in parts if p.strip()) or None


def fetch_fulltext(pmcid: str) -> str | None:
    """Open-access full text from PMC as Markdown, or None if PMC won't give it."""
    params = {"db": "pmc", "id": pmcid.replace("PMC", ""), "retmode": "xml", "tool": "rare-disease-cs224v"}
    if os.environ.get("NCBI_API_KEY"):
        params["api_key"] = os.environ["NCBI_API_KEY"]
    try:
        with urllib.request.urlopen(EUTILS + "?" + urllib.parse.urlencode(params), timeout=90) as r:
            root = ET.fromstring(r.read())
    except Exception as e:  # noqa: BLE001
        print(f"    PMC fetch failed for {pmcid}: {e}")
        return None
    finally:
        time.sleep(0.4)
    return jats_to_md(root)


EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
UNPAYWALL = "https://api.unpaywall.org/v2/"
UNPAYWALL_EMAIL = os.environ.get("UNPAYWALL_EMAIL", "yupar26@stanford.edu")
STANFORD_PROXY = "https://stanford.idm.oclc.org/login?url="
HEADERS = {"User-Agent": f"rare-disease-cs224v/1.0 (mailto:{UNPAYWALL_EMAIL})"}


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(60_000_000)


def europepmc_fulltext(pmid: str) -> tuple[str, str] | None:
    """(Markdown, PMCID) of the paper's full text in Europe PMC, or None. Europe PMC
    serves open-access articles and author manuscripts, some of which PMC's own
    service does not return."""
    try:
        q = urllib.parse.urlencode({"query": f"EXT_ID:{pmid} AND SRC:MED", "resultType": "lite", "format": "json"})
        hits = json.loads(_get(f"{EUROPEPMC}/search?{q}", 30)).get("resultList", {}).get("result", [])
        rec = next((h for h in hits if str(h.get("pmid")) == pmid), None)
        if not rec or not rec.get("pmcid") or rec.get("inEPMC") != "Y":
            return None
        md = jats_to_md(ET.fromstring(_get(f"{EUROPEPMC}/{rec['pmcid']}/fullTextXML", 90)))
        return (md, rec["pmcid"]) if md else None
    except Exception as e:  # noqa: BLE001
        print(f"    Europe PMC failed for {pmid}: {type(e).__name__}: {e}")
        return None
    finally:
        time.sleep(0.2)


def unpaywall_pdf(doi: str, dest: Path) -> str | None:
    """Download a legal open-access PDF of `doi` (found through Unpaywall) to `dest`.
    Returns where it came from (e.g. "publisher", "repository"), or None. Only
    locations Unpaywall lists as open access are tried, and only a real PDF is kept."""
    if not doi:
        return None
    if dest.exists():
        return "earlier download"
    try:
        data = json.loads(_get(UNPAYWALL + urllib.parse.quote(doi) + "?" +
                               urllib.parse.urlencode({"email": UNPAYWALL_EMAIL}), 30))
    except Exception as e:  # noqa: BLE001
        print(f"    Unpaywall lookup failed for {doi}: {type(e).__name__}: {e}")
        return None
    locations = [data.get("best_oa_location")] + list(data.get("oa_locations") or [])
    seen = set()
    for loc in locations:
        url = (loc or {}).get("url_for_pdf")
        if not url or url in seen:
            continue
        seen.add(url)
        try:
            blob = _get(url, 90)
        except Exception as e:  # noqa: BLE001
            print(f"    {loc.get('host_type', '?')} PDF refused ({type(e).__name__}): {url[:80]}")
            continue
        finally:
            time.sleep(0.3)
        if not blob.startswith(b"%PDF"):
            continue  # a landing page or a bot check, not the PDF
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
        return str(loc.get("host_type") or "open access")
    return None


def pdf_text_words(pdf: Path) -> int | None:
    """Words of extractable text in a PDF, or None if no PDF reader is available.

    Uses pypdfium2 (installed with SLIDERS, so run this script with SLIDERS'
    environment), else the pdftotext command, else gives up.
    """
    try:
        import pypdfium2 as pdfium  # noqa: PLC0415

        doc = pdfium.PdfDocument(str(pdf))
        try:
            return sum(len(doc[i].get_textpage().get_text_range().split()) for i in range(len(doc)))
        finally:
            doc.close()
    except ImportError:
        pass
    import subprocess  # noqa: PLC0415

    try:
        txt = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, timeout=60).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("  (cannot check PDFs for image-only pages: run this with SLIDERS' environment, see the top of the file)")
        return None
    return len(txt.split())



def main() -> None:
    mim = sys.argv[1]
    task = json.loads((SHELDON / "data/omim/evaluation" / f"{mim}.json").read_text())["test"][0]
    omim_refs = {str(g["pmid"]) for g in task["output"] if g.get("pmid")}   # reporting only
    chosen = selection(mim)
    picked = {str(p["pmid"]): p for p in chosen["papers"]}
    pmids = list(picked)
    print(f"{mim} {chosen['symbol']}: {len(pmids)} papers selected of {chosen['n_kept_by_judge']} the judge kept")

    abstracts_only = "--abstracts" in sys.argv
    use_pmc = not abstracts_only and "--no-pmc" not in sys.argv
    use_oa = use_pmc and "--no-oa" not in sys.argv     # Europe PMC + Unpaywall
    meta = fetch(pmids)
    pmc = pmcids(pmids) if use_pmc else {}
    pdf_dirs = [ROOT / "data/pdfs" / mim, ROOT / "data/pdf" / mim]
    pdf_dir = pdf_dirs[0]

    def find_pdf(p: str) -> Path | None:
        for d in pdf_dirs:
            for name in (f"{p}.pdf", f"pmid_{p}.pdf"):
                if (d / name).exists():
                    return d / name
        return None
    out = OUT_ROOT / mim
    out.mkdir(parents=True, exist_ok=True)
    for stale in list(out.glob("pmid_*.md")) + list(out.glob("pmid_*.pdf")):
        stale.unlink()  # rebuild cleanly; a paper may switch between abstract, full text and PDF
    content_kind: dict[str, str] = {}
    for p in pmids:
        m = meta.get(p)
        if not m:
            print(f"  ! {p}: not returned by PubMed, skipped")
            continue
        authors = ", ".join(m["authors"][:6]) + (", et al." if len(m["authors"]) > 6 else "")
        header = (
            f"# {m['title']}\n\n- PMID: {p}\n- Authors: {authors}\n- Year: {m['year']}\n"
            f"- Journal: {m['journal']}\n- Publication type: {', '.join(m['pubtype'])}\n"
        )
        abstract = m["abstract"] or "_No abstract available in PubMed._"
        # 1. Your PDF, if it has real text.
        pdf = None if abstracts_only else find_pdf(p)
        if pdf is not None:
            words = pdf_text_words(pdf)
            if words is not None and words < 500:
                print(f"  ! {pdf.name}: only {words} words of text -- probably saved by printing the page "
                      f"(pages are images). Re-download with the site's PDF/Download button.")
                pdf = None
        if pdf is not None:
            shutil.copy(pdf, out / f"pmid_{p}.pdf")
            content_kind[p] = "full text (your PDF)"
            print(f"  pmid_{p}.pdf   {content_kind[p]:<40} {'':>7}        {m['title'][:50]}")
            continue
        # 2. No usable PDF: open-access full text from PubMed Central, unless --no-pmc.
        full = fetch_fulltext(pmc[p]) if (p in pmc and use_pmc) else None
        source = "PMC"
        # 3. Europe PMC: open-access articles and author manuscripts PMC's service skips.
        if not full and use_oa:
            got = europepmc_fulltext(p)
            if got:
                full, pmc[p] = got
                source = "Europe PMC"
        if full:
            doc = header + f"- PMCID: {pmc[p]}\n\n## Abstract\n\n{abstract}\n\n{full}\n"
            content_kind[p] = f"full text ({source})"
        else:
            # 4. A legal open-access PDF found through Unpaywall, if it has real text.
            oa = ROOT / "data/pdfs" / mim / "oa" / f"{p}.pdf"
            host = unpaywall_pdf(m.get("doi", ""), oa) if use_oa else None
            if host:
                words = pdf_text_words(oa)
                if words is not None and words < 500:
                    print(f"  ! {p}: open-access PDF has only {words} words of text, not used")
                    host = None
            if host:
                shutil.copy(oa, out / f"pmid_{p}.pdf")
                content_kind[p] = f"full text (open-access PDF, {host})"
                print(f"  pmid_{p}.pdf   {content_kind[p]:<40} {'':>7}        {m['title'][:50]}")
                continue
            # 5. The abstract; the paper goes on the to-download list.
            doc = header + f"\n## Abstract\n\n{abstract}\n"
            content_kind[p] = "abstract only" + (" (in PMC, no open full text)" if p in pmc else "")
        (out / f"pmid_{p}.md").write_text(doc, encoding="utf-8")
        print(f"  pmid_{p}.md    {content_kind[p]:<40} {len(doc):>7} chars  {m['title'][:50]}")

    omim_text = ROOT / "data/omim_text" / f"{mim}.md"
    stale_omim = out / f"omim_{mim}.md"
    if "--with-omim" not in sys.argv:
        if stale_omim.exists():
            stale_omim.unlink()  # never leave the answer key in a folder used for generation
    elif omim_text.exists():
        (out / f"omim_{mim}.md").write_text(omim_text.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"  copied OMIM entry text -> omim_{mim}.md")
    else:
        print(f"  (no OMIM text yet: paste the entry into {omim_text.relative_to(ROOT)} and rerun to include it)")

    with (OUT_ROOT / f"{mim}_sources.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pmid", "doi", "category", "confidence", "in_final_answer", "why_selected", "in_omim",
                    "content", "year", "title"])
        for p in pmids:
            m, j = meta.get(p, {}), picked[p]
            w.writerow([p, m.get("doi", ""), j.get("category", ""), j.get("confidence", ""), int(bool(j.get("in_final_answer"))),
                        j.get("why_selected", ""), int(p in omim_refs), content_kind.get(p, "missing"),
                        m.get("year", ""), m.get("title", "")])
    print(f"  sources -> {(OUT_ROOT / f'{mim}_sources.csv').relative_to(ROOT)}")
    kinds = {}
    for k in content_kind.values():
        kinds[k] = kinds.get(k, 0) + 1
    print("  content:", ", ".join(f"{v} {k}" for k, v in kinds.items()))
    missing = [p for p, k in content_kind.items() if k.startswith("abstract")]
    todo = OUT_ROOT / f"{mim}_to_download.md"
    if missing and not abstracts_only:
        lines = [f"# {mim} {chosen['symbol']}: papers with no free full text ({len(missing)})", "",
                 "Open each link, sign in with your Stanford account, download the PDF with the site's own",
                 f"download button (not print-to-PDF), save it under the name shown, then rerun build_docs.py {mim}.", ""]
        for p in missing:
            m = meta.get(p, {})
            link = (STANFORD_PROXY + "https://doi.org/" + m["doi"]) if m.get("doi") else \
                f"https://pubmed.ncbi.nlm.nih.gov/{p}/"
            lines += [f"- [ ] {m.get('title', p)} ({m.get('year', '')})",
                      f"  - link: {link}",
                      f"  - save as: data/pdfs/{mim}/{p}.pdf", ""]
        todo.write_text("\n".join(lines), encoding="utf-8")
        print(f"  {len(missing)} papers still abstract-only: links to download them by hand in "
              f"{todo.relative_to(ROOT)}")
    elif todo.exists():
        todo.unlink()

if __name__ == "__main__":
    main()
