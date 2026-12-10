# Automated generation of OMIM-style database entries for novel rare diseases

![Overview of our approach](assets/approach.png)

## Abstract

OMIM is a leading reference database for clinicians and scientists who study and treat rare diseases. Its entries are written by hand from the literature, so a newly-described disease can go without one for a long time. Our system helps with this by generating OMIM-style entries automatically. Given a disease's name, the system (1) retrieves relevant papers from PubMed with SHELDON, an agentic search method equipped with PubMed tools and general skills; (2) re-screens every paper the agent saw with an LLM judge; (3) extracts atomic claims with supporting quotes using SLIDERS; and (4) writes the entry section by section using only the extracted claims.

## Setup

```bash
git clone --recurse-submodules https://github.com/HninYupar/auto-generate-omim-entries.git
cd auto-generate-omim-entries
make setup             # uv venv --python 3.12 && uv pip install -e ".[dev]"
cp .env.example .env   # then fill in OPENAI_BASE_URL and OPENAI_API_KEY
```

You also need the [Codex CLI](https://github.com/openai/codex), installed and logged in.

To check the install, run:
```bash
.venv/bin/sheldon check
.venv/bin/sheldon smoke
```

## Activate the environment

Activate the virtual environment once per terminal:

```bash
source .venv/bin/activate
```

Run `deactivate` to leave it.

## How to run the system

### 1. Retrieval: run SHELDON

SHELDON searches PubMed for each disease's papers. Every experiment is one config, run with `sheldon run -c <config>`. There is one config per setting (baseline, each skill, the skill library) for each split.

**Training**: the 10 diseases in `data/omim/training/`, configs in `configs/omim/training/`:

```bash
sheldon run -c configs/omim/training/omim_skill_screening.yaml
```

**Evaluation**: the 10 held-out diseases in `data/omim/evaluation/`, configs in `configs/omim/evaluation/`:

```bash
sheldon run -c configs/omim/evaluation/omim_skill_screening.yaml
```

Useful flags:

- `--dry-run`: print the resolved config and run nothing
- `--task <MIM>,<MIM>`: run only these diseases, by MIM number
- `-n 3`: run only the first 3 tasks
- `--max-usd 1.0`: set the budget per task

Each run writes a folder under `runs/` with `config.json`, `predictions.jsonl`, `scores.jsonl`, the retrievals and a trace of every model call. A rerun resumes where the last one stopped.

### 2. Screening: run the LLM judge

The judge re-screens every paper SHELDON saw for a disease and keeps the ones that add relevant information to its entry. It never sees OMIM's reference list. Run it on a finished run's folder:

```bash
sheldon judge runs/<run_dir>
```

It writes the kept papers to `runs/<run_dir>/judge/<tag>/relevant.json`, which the next step reads. Add `--dry-run` to count the papers and estimate the cost first, or `--task <MIM>` to judge one disease.

### 3. Extraction: run SLIDERS

SLIDERS extracts atomic claims, each with a supporting quote, from the papers the judge kept. These steps run one disease at a time (`<MIM>` is its OMIM number) on the judged screening evaluation run, whose path is set in `JUDGE` in `scripts/select_papers.py`, so point it at your own run first.

First pick the papers and fetch their full text:

```bash
python scripts/select_papers.py <MIM>   # pick up to 25 of the judge's kept papers
python scripts/build_docs.py <MIM>      # fetch their full text into data/sliders_docs/<MIM>/
```

Then run SLIDERS from its own folder, which has its own environment and `.env` (see `sliders/.example.env`):

```bash
cd sliders
uv run python ../scripts/run_sliders_disease.py <MIM>          # claims from the papers
cd ..
```

### 4. Generation: write the entry

```bash
python scripts/generate_entry.py <MIM>
```

This writes the entry section by section using only the extracted claims, citing each sentence's papers.

## What's in the repo

```
auto-generate-omim-entries/
├── configs/
│   ├── default.yaml                         # defaults every config extends
│   └── omim/
│       ├── training/                        # one config per setting, on the training diseases
│       │   ├── omim_baseline.yaml           # SHELDON with no skills
│       │   ├── omim_skill_literature_search.yaml
│       │   ├── omim_skill_screening.yaml
│       │   ├── omim_skill_rare_disease_genetics.yaml
│       │   └── omim_skill_library.yaml      # all three skills, SHELDON picks which to use
│       └── evaluation/                      # the same five configs, on the held-out diseases
├── data/omim/
│   ├── training/<MIM>.json                  # 10 training diseases, with OMIM's reference list as the answer key
│   └── evaluation/<MIM>.json                # 10 held-out evaluation diseases
├── skills/
│   ├── literature-search/SKILL.md           # how to search a bibliographic database thoroughly
│   ├── screening/SKILL.md                   # how to decide which retrieved papers belong in the answer
│   ├── rare-disease-genetics/SKILL.md       # how the literature on a Mendelian disease is structured and named
│   ├── test-canary/SKILL.md                 # test skill: asks for a marker word, to check skills reach every stage
│   └── test-after-2024/SKILL.md             # test skill: only papers from 2024 on, to check skills are followed
├── scripts/
│   ├── select_papers.py                     # pick the judge's kept papers for each disease
│   ├── build_docs.py                        # fetch their full text as SLIDERS input
│   ├── run_sliders_disease.py               # run SLIDERS on one disease's papers
│   ├── generate_entry.py                    # write the OMIM-style entry from the extracted claims
│   ├── evaluate_entry.py                    # compare the entry with the real OMIM entry
│   └── check_skills.py                      # check that a run's skills reached SHELDON's prompts
├── sheldon/
│   ├── benchmarks/
│   │   └── omim.py                          # the OMIM task: loads diseases, gives SHELDON PubMed tools, scores recall by PMID
│   └── ...                                  # the SHELDON framework
└── sliders/                                 # SLIDERS (git submodule)
```

📄 [Read the example report (PDF)](examples/621600.pdf), generated for OMIM 621600. Compare it with the [real OMIM entry](https://omim.org/entry/621600).
