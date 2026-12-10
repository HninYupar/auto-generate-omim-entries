"""Run SLIDERS on one disease's papers with a fixed table design.

SLIDERS lives in auto-generate-omim-entries/sliders/ (a git submodule of this repo; set
SLIDERS_DIR to use a copy elsewhere). Run this from that folder, so SLIDERS' own
environment and .env are used:

    cd ~/Documents/CS224V/final_project/auto-generate-omim-entries/sliders
    uv run python ../scripts/run_sliders_disease.py 621600
    uv run python ../scripts/run_sliders_disease.py 621600 --omim    # the OMIM entry alone, for evaluation

Reads  auto-generate-omim-entries/data/sliders_docs/<MIM>/*      (made by scripts/build_docs.py)
Writes <judge>/sliders/<MIM>/                      (answer, CSV tables, JSON), next to
       the judge's output for the screening evaluation run, so the extracted findings
       sit with the papers they came from.

The schema is pinned so every disease gets the same two tables:
  Paper    - one row per paper: who the patients are (gene, inheritance, zygosity,
             counts) and whether they match THIS disease. Answers Task 2a.
  Finding  - one row per clinical / genetic / functional finding, with the paper
             it came from. Compared against OMIM's own findings for Task 2b.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sliders.run import run_sliders

import os  # noqa: E402

REPO = Path(__file__).resolve().parent.parent                       # auto-generate-omim-entries/
SLIDERS_DIR = Path(os.environ.get("SLIDERS_DIR", REPO / "sliders"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_papers import JUDGE  # noqa: E402


def disease_card(mim: str) -> str:
    inp = json.loads((REPO / "data/omim/evaluation" / f"{mim}.json").read_text())["test"][0]["input"]
    return f"{inp['disease'].title()} ({inp['symbol']}, OMIM {mim}), caused by variants in {inp['gene']}"


SCHEMA = {
    "tables": [
        {
            "name": "Paper",
            "description": "One row per source document, describing the patients or experiments it reports.",
            "fields": [
                {"name": "pmid", "data_type": "str", "description": "PubMed ID of the document (from its PMID line); 'OMIM' for the OMIM entry text.", "required": True},
                {"name": "paper_type", "data_type": "str", "description": "case report, cohort/case series, functional study, animal model, review, or other."},
                {"name": "gene", "data_type": "str", "description": "Gene(s) whose variants the patients carry or the study examines."},
                {"name": "inheritance", "data_type": "str", "description": "Inheritance/zygosity of the reported patients: biallelic (homozygous or compound heterozygous), monoallelic (heterozygous / de novo), mixed, or not stated."},
                {"name": "n_patients", "data_type": "int", "description": "Number of patients reported with variants in the gene; null if none or not stated."},
                {"name": "n_families", "data_type": "int", "description": "Number of families reported; null if not stated."},
                {"name": "main_phenotype", "data_type": "str", "description": "The main clinical picture of the reported patients, in a few words."},
                {"name": "matches_target_disease", "data_type": "str", "description": "yes / partly / no: do the reported patients match the target disease named in the question (same gene AND same inheritance AND compatible phenotype)?"},
                {"name": "match_reason", "data_type": "str", "description": "One sentence explaining matches_target_disease."},
            ],
        },
        {
            "name": "Finding",
            "description": "One row per distinct clinical, genetic or functional finding stated in a document.",
            "fields": [
                {"name": "pmid", "data_type": "str", "description": "PubMed ID of the document stating the finding; 'OMIM' for the OMIM entry text.", "required": True},
                {"name": "category", "data_type": "str", "description": "phenotype, onset, imaging, inheritance, variant, mechanism, animal model, treatment, or prognosis.", "required": True},
                {"name": "finding", "data_type": "str", "description": "The finding as one short self-contained statement.", "required": True},
                {"name": "n_patients_with_finding", "data_type": "int", "description": "How many patients showed it, if stated."},
                {"name": "patient_inheritance", "data_type": "str", "description": "Inheritance of the patients the finding is about: biallelic, monoallelic, mixed, or not stated."},
            ],
        },
    ]
}


def omim_only_docs(mim: str) -> Path:
    """A folder holding only the OMIM entry text, for `--omim`."""
    src = REPO / "data/omim_text" / f"{mim}.md"
    if not src.exists():
        sys.exit(f"no OMIM text at {src}: paste the entry from https://omim.org/entry/{mim} there first")
    docs = REPO / "data/sliders_docs" / f"{mim}_omim"
    docs.mkdir(parents=True, exist_ok=True)
    for old in docs.glob("*"):
        old.unlink()
    (docs / f"omim_{mim}.md").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return docs


def main() -> None:
    mim = sys.argv[1]
    if "--omim" in sys.argv:
        # The OMIM entry alone, with the same schema, so its claims compare one to one with the
        # papers' findings (scripts/evaluate_entry.py). Derived from OMIM's text, so it stays
        # under data/ (gitignored) and is never read by the generation step.
        docs = omim_only_docs(mim)
        out = REPO / "data/sliders_omim" / mim
    else:
        docs = REPO / "data/sliders_docs" / mim
        if not docs.is_dir():
            sys.exit(f"no documents at {docs}: run scripts/build_docs.py {mim} first")
        out = JUDGE / "sliders" / mim
    out.mkdir(parents=True, exist_ok=True)
    target = disease_card(mim)
    question = (
        f"Target disease: {target}. For every document, describe the patients or experiments it reports "
        f"(gene, inheritance/zygosity, number of patients, main phenotype) and say whether they match the "
        f"target disease. Then list every clinical, genetic and functional finding each document states, "
        f"with the document it comes from. Which documents describe the target disease, and which findings "
        f"appear only in documents other than the OMIM entry?"
    )
    print(f"SLIDERS on {len(list(docs.glob('pmid_*')) + list(docs.glob('omim_*')))} documents for: {target}")
    if "--omim" not in sys.argv and any(docs.glob("omim_*")):
        print("  ! the OMIM entry text is in this folder (build_docs.py --with-omim): fine for analysis,"
              " but do not generate an entry from these results")
    result = run_sliders(
        docs=str(docs),
        question=question,
        config_path=str(SLIDERS_DIR / "configs/rare_disease_sliders.yaml"),
        schema=SCHEMA,
        debug=True,
        verbose=True,
        output_dir=str(out),
        return_full_result=True,
    )
    (out / "answer.md").write_text(result["answer"], encoding="utf-8")
    print("\n=== ANSWER ===\n" + result["answer"])
    print(f"\nTables (CSV) under: {out}/intermediate_tables/")
    print(f"Full results JSON:  {result.get('results_json_path')}")


if __name__ == "__main__":
    main()
