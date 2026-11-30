<div align="center">

# SHELDON

### Reasoning through Dual Search over Hypothesis and Observation Spaces

[Harshit Joshi](https://harshitjoshi.com)\* &nbsp;·&nbsp; Priyank Shethia\* &nbsp;·&nbsp; [Monica S. Lam](https://suif.stanford.edu/~lam)

Stanford University &nbsp;·&nbsp; \*equal contribution

<br>

[![arXiv](https://img.shields.io/badge/arXiv-2610.18025-b31b1b.svg)](https://arxiv.org/abs/2610.18025)
[![Paper](https://img.shields.io/badge/Paper-PDF-blue.svg)](https://sheldon.genie.stanford.edu/sheldon.pdf)
[![Project page](https://img.shields.io/badge/Project-page-8A2BE2.svg)](https://sheldon.genie.stanford.edu)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg)](pyproject.toml)

<br>

<img src="https://sheldon.genie.stanford.edu/intro_fig.png" alt="SHELDON searches a hypothesis space and an observation space jointly" width="100%">

<sub><i>(a) SHELDON searches a hypothesis space and an observation space jointly; edges in the hypothesis space are refinements. (b) New hypotheses drive improvements on a system-optimization task. (c) Scores on DiagnosisArena, ORCA-Bench, ARC-AGI-2, and QNN circuit topology.</i></sub>

</div>

<br>

## Abstract

Test-time scaling has enabled large language models to solve increasingly
complex reasoning, discovery, and optimization tasks, but existing approaches
often suffer from fixed search strategies, or hypothesis-centric reasoning that
under-explores informative evidence.

Inspired by the hypothetico-deductive method and dual-space models of scientific
discovery, we introduce SHELDON, a scientific reasoning harness that jointly
models hypothesis and observation spaces. By treating observations as
first-class objects, SHELDON can identify gaps in its current understanding,
uncover new hypotheses, and design investigations that better distinguish among
alternatives. Across diagnosis, abstract reasoning, and optimization benchmarks,
SHELDON outperforms evaluated baselines by up to 26.7 points. On system root
cause analysis tasks, SHELDON discovers 29.8 percentage points more ground-truth
causes and investigates 34.4 percentage points more of the discovered causes
than other baselines, demonstrating that joint hypothesis-observation search
leads to broader and more effective scientific reasoning at test time.

<br>

## Results

All methods use GPT-5.6-terra at its default reasoning effort; SHELDON delegates
code implementation to GPT-5.6-luna. Best score per column in **bold**.

### Diagnosis, root-cause analysis, abstract reasoning, circuit discovery

| Method | Family | DiagnosisArena | ORCA-Bench | ARC-AGI-2 | QNN topology |
|:--|:--|--:|--:|--:|--:|
| ReAct | Reasoning agent | 72.00 | 40.00 | 25.00 | 0.80 |
| Codex | Coding agent | 76.00 | 40.00 | 24.44 | 0.82 |
| EvoX | Meta-evolution | — | — | 47.50 | 0.85 |
| RLM | Recursive agent | 78.00 | 40.00 | 15.00 | 0.48 |
| GoS | Reasoning agent | 68.00 | 30.00 | — | — |
| **SHELDON** | Scientific reasoning | **84.00** | **66.67** | **59.17** | **1.00** |

### Molecular optimization (DOCKSTRING)

Best molecule each method docked within 1,000 docking calls, per protein
target. *Library best* is the top of the 260k-compound DOCKSTRING database.

| Method | ADRB1 | CDK2 | PPARA | PPARG | F2 | PGR |
|:--|--:|--:|--:|--:|--:|--:|
| Codex | 5.97 | 6.92 | 7.46 | 6.38 | 9.31 | 7.40 |
| ReAct | 8.49 | 8.32 | 8.98 | 8.40 | 7.79 | 7.67 |
| EvoX | 8.63 | 7.19 | 8.62 | 7.41 | 8.36 | 9.17 |
| CORAL | 11.01 | 9.32 | 9.64 | **9.69** | 9.10 | **10.65** |
| **SHELDON** | **11.26** | **10.26** | **9.85** | 9.47 | **9.85** | 9.99 |
| *Library best* | *11.33* | *9.53* | *9.91* | *9.53* | *9.31* | *9.74* |

### System optimization (ADRS)

Mean / best over three runs per method on the same hardware. Higher is better
except Cloudcast, where the score is a cost. *Human best* is the task's
published reference solution.

| Method | EPLB | PRISM | Cloudcast ↓ | Txn scheduling | LLM-SQL |
|:--|--:|--:|--:|--:|--:|
| Codex | **0.1441** / **0.1441** | 25.60 / 25.65 | 677.10 / 618.10 | 3069 / 3558 | 0.6877 / 0.7109 |
| ReAct | 0.1440 / 0.1440 | 26.24 / **26.26** | 621.11 / 618.10 | 3932 / 4000 | 0.7001 / 0.7069 |
| EvoX | 0.1318 / 0.1433 | **26.26** / **26.26** | 618.10 / 618.08 | 4009 / 4184 | 0.7149 / 0.7196 |
| ScientistOne | 0.1319 / 0.1440 | **26.26** / **26.26** | 624.10 / 618.10 | 2533 / 3962 | 0.7034 / 0.7137 |
| Arbor | 0.1433 / 0.1435 | 26.25 / **26.26** | 618.80 / 618.10 | 3668 / 3759 | 0.7130 / 0.7218 |
| CORAL | 0.1436 / 0.1436 | **26.26** / **26.26** | 619.00 / 619.00 | 4077 / 4201 | 0.7115 / 0.7163 |
| **SHELDON** | **0.1441** / **0.1441** | **26.26** / **26.26** | **618.09** / **618.07** | **4198** / **4274** | **0.7204** / **0.7245** |
| *Human best* | *— / 0.1265* | *— / 21.89* | *— / 626.24* | *— / 2724.8* | *— / 0.6920* |

### Ablations

| Variant | DiagnosisArena | ORCA-Bench | ARC-AGI-2 | QNN topology |
|:--|--:|--:|--:|--:|
| **SHELDON (full)** | **84.00** | **66.67** | **59.17** | **1.00** |
| without comparative analysis | 78.00 | 56.67 | 50.00 | 0.883 |
| without observation space | 70.00 | 53.33 | 50.00 | 0.867 |
| without continued exploration | 82.00 | 53.33 | 57.70 | 0.733 |

Removing the observation space costs the most, and most consistently. Full
tables, per-task costs, and the coverage analysis are in the
[paper](https://sheldon.genie.stanford.edu/sheldon.pdf).

<br>

## Getting started

### Install

```bash
git clone https://github.com/stanford-oval/sheldon.git
cd sheldon
make setup            # uv venv + editable install
cp .env.example .env  # fill in one provider
```

`.env` takes either an OpenAI-compatible endpoint (`OPENAI_BASE_URL`,
`OPENAI_API_KEY`) or `ANTHROPIC_API_KEY`. Model names are whatever your
endpoint serves; set `model:` in `configs/default.yaml` or pass `--model`.

Check the install without an API key:

```bash
make smoke            # the full pipeline, offline, against a scripted model
sheldon ls            # registered benchmarks, methods and engines
sheldon check         # which benchmark data is present
```

### Run

The method is registered as `sheldon`. A first run on ARC-AGI-2:

```bash
scripts/fetch_arc.sh
sheldon run -b arc-agi-2 -m sheldon -n 10 --tag pilot
sheldon report
```

### Configs

A run is described by a YAML config. `configs/default.yaml` is the baseline;
an experiment config extends it and overrides what it changes, and
`configs/experiments/` holds the ones behind the tables above:

```bash
sheldon run -c configs/experiments/087_arc_agi_2_sheldon_session.yaml
sheldon run -c configs/experiments/087_dockstring_sheldon_terra.yaml
sheldon run -c configs/experiments/082_skydiscover_llm_sql_sheldon_terra.yaml
```

A config has four parts. Everything in the first three is hashed into the run
id, so a changed setting is a different run; the execution block is not.

```yaml
extends: ../default.yaml

# what: the cell
benchmark: arc-agi-2
split: eval            # or a benchmark-specific split, listed in its module's `splits`
limit: 20              # tasks per cell; null = the whole split
seed: 0                # subsample seed, so every method sees the same tasks
method: sheldon        # sheldon | direct | best-of-n

# how: the model and the engine
engine: toolloop       # toolloop | simple | react | codex | rlm | rlm_tools
provider: auto         # auto | openai | anthropic
model: gpt-5.6-terra
effort: default        # default (ask for none) | low | medium | high | xhigh | max
max_tokens: 16000
thinking: true

# how much: per-task budget; the loop stops at whichever binds first
max_rounds: 4          # null lifts a cap
max_calls: 40
max_usd: 1.0
max_seconds: null

# execution: changes speed, never the numbers
concurrency: 8         # tasks in flight
cache: true            # model calls cached on disk
resume: true           # finished tasks are skipped on re-run
tag: exp087
notes: one line for the report

params:                # method knobs; see the table below
  mode: session
  rounds: 6
```

Every field can be set from the command line, which wins over the file:
`--model`, `--effort`, `--engine`, `--rounds`, `--max-usd`, `--max-calls`,
`--task <id,id>`, `--tag`, `--no-cache`. A method parameter is `-p key=value`
with a JSON value, nested with dots:

```bash
sheldon run -c configs/experiments/087_arc_agi_2_sheldon_session.yaml \
  --model gpt-5.6-luna --max-usd 4 \
  -p mode=staged -p select_k=3 -p benchmark_opts.isolate=true
sheldon run -c ... --dry-run     # print the resolved config and exit
```

### Hyperparameters

The method's knobs live under `params:`. Defaults are the code's; the ones
the experiment configs change most are at the top.

| Parameter | Default | What it does |
|:--|:--|:--|
| `mode` | `staged` | `staged` asks each stage in a fresh call over freshly rendered state; `session` runs a round's deciding stages as turns of one conversation (needs a native tool-loop engine) |
| `rounds` | `6` | rounds per task, within `max_rounds` |
| `n_initial` | `5` | hypotheses explore opens with in round 1 |
| `n_explore` | `3` | hypotheses explore adds in each later round |
| `select_k` | `5` | hypotheses tested per round; kept ones take no slot |
| `max_regions` | `10` | regions per space (hypothesis map and observation map each); when a map is full, a merge call before explore asks the model which regions to fold together, and the merged region keeps its history. `0` lifts the cap |
| `set_aside_cooldown` | `3` | rounds a shelved hypothesis waits before explore may revive it |
| `stagnation_rounds` | `2` | rounds without a new best score or observation before the whole shelf unlocks |
| `plan` | `true` | one call before round 1 separates the problem from the specification of the answer |
| `candidate_analysis_max_evals` | `3` | evaluator runs per hypothesis per round, on benchmarks with a scoring function |
| `candidate_analysis_patience` | `2` | measured iterations in a row that fail to improve before the local loop stops |
| `candidate_analysis_min_gain_pct` | `0.5` | the improvement, in percent of the seed's score, that counts as progress |
| `candidate_analysis_concurrent` | `true` | run a round's local loops at once |
| `candidate_analysis_engine` | the run's engine | the engine that builds and tests artifacts, with its own `candidate_analysis_engine_params` |
| `stage_probes` | `true` | let the deciding stages search before deciding; `<stage>_probes` overrides one |
| `<stage>_probe_calls` | explore `8`, select `2`, candidate_analysis `12`, comparative_analysis `10`, exploit `4`, finalize `6` | tool-call ceiling for one call of that stage |
| `comparative_analysis` | `true` | `false` skips the stage that tests a round's hypotheses against each other; the round goes from the candidate analyses to exploit |
| `observation_memory` | `run` | `round` shows each round, and the closing call, only what that round observed and retrieved |
| `explore_new` | `every_round` | `first_round` has explore propose hypotheses in round 1 only |
| `finalize_allowance_usd` | `0` | dollars the closing call may spend whatever the rounds left of `max_usd`, so a task that spent its budget still closes with its tools; `0.5` in the ORCA-Bench config, where the answer is a report file |
| `observations` | `shared` | `attached` keeps each observation only under the hypothesis it was filed on (one judged against several is filed once for each), as content and sources: no stage sees a shared list or any evidence map -- no observation ids, regions, verdicts, reasons or support/refute counts, and the ranking uses scores alone. The closing call sees the hypotheses with what was filed on each, not the retrievals |
| `explore_looks` | `true` | `false` offers explore no tools and drops its prompt's line telling it to look before proposing |
| `observation_regions` | `true` | `false` removes the observation map: no observation regions in explore, candidate or comparative analysis, and observations are filed without a region |
| `finalize` | `ranked` | how the closing call is asked: `ranked` from the hypotheses ranked best first with their observations and an index of the retrievals; `evidence` from the task statement as given, the hypotheses unranked, the observations, and every result the run retrieved in full |
| `finalize_retrievals` | `true` | `false` shows the closing call only the hypotheses and observations: no retrieval index under `ranked`, no retrieved results under `evidence` |
| `finalize_program` | `false` | `true` asks the `ranked` closing call, where candidates are executable, to answer with code: the artifact of a hypothesis that reproduces every demonstration, else a `transform` program, rather than a grid typed by hand |
| `probes` | `[web_search, web_fetch, run_shell]` | the generic tools every stage can reach, beside the benchmark's own; `[]` leaves only the benchmark's. The two web tools are offered only under `web_tools: true` |
| `web_tools` | `false` | whether agents may use the web: the `web_search` and `web_fetch` tools, and Codex's own web search |
| `network_jail` | on where the benchmark has one | whether agents' commands are cut off from the network; see below |
| `benchmark_opts` | `{}` | per-benchmark switches, such as `isolate`, `max_evaluations`, `max_docking_calls` |
| `offer_tools` | per benchmark | whether an engine that brings its own tools is also offered ours |

**The network jail.** Under `network_jail: true` each of an agent's commands
runs in a network namespace of its own. It reaches the local services the
task declares and nothing else: no other port on this machine, no DNS, no
internet. Codex, which calls the model from inside the sandbox, reaches the
endpoint through a proxy on the host; the API key stays with that proxy, and
Codex holds a token only the proxy accepts. ORCA-Bench and DiagnosisArena
have the jail, and it is on there unless a config turns it off. The other
benchmarks do not have one yet: their agents' commands share the machine's
network, their configs say `network_jail: false`, and `true` stops the run
before it starts. The
`rlm` engine cannot run under the jail. The jail covers the agent's commands;
a web search the model provider runs on its side is `web_tools`.

`direct` and `best-of-n` take `n` (default `5`) and `test_rule`, and nothing
else.

### Engines

An engine is how one "ask the model, let it act" step runs. The benchmark
decides which tools exist and the method decides the strategy; the engine is
the piece you swap to change what executes a step, without touching either.
`sheldon ls` lists them.

| Engine | What it is | When to use it |
|:--|:--|:--|
| `toolloop` | the provider's native tool-calling loop (default) | any endpoint with tool support; every call is cached and budgeted |
| `simple` | one completion, tools ignored | the no-tools ablation, or an endpoint with no tool support |
| `react` | Thought / Action / Observation as text, parsed by the harness | a proxy that mangles tool schemas, or a paper's ReAct baseline |
| `codex` | the Codex CLI as the step, with our probes served to it over MCP | a coding agent in the loop; needs `codex` on `PATH` |
| `rlm` | a Recursive Language Model: a REPL the model programs, with sub-calls on its own context | the RLM baseline where the whole task is in the prompt; needs the `rlm` package in the venv |
| `rlm_tools` | a Recursive Language Model with the task's tools as functions in its REPL | the RLM baseline where the task has to be investigated; needs the sandbox and the network jail, and the `rlm` package in the venv or in `rlm_python` |

Pick one with `engine:` in the config or `--engine` on the command line, and
tune it under `params.engine_params`:

```yaml
engine: codex
params:
  engine_params:
    mode: research        # research: workspace-write and network for its commands; reason: read-only
    reasoning: default    # defaults to the run's `effort`
    timeout: 2400         # seconds per codex call
    isolate: true         # run under bubblewrap, like the benchmark's own shell
    cwd: scratch/codex-work
    usd_watchdog: true    # kill a call at the remaining budget; codex is told the limit
    serve_probes: true    # false: codex with nothing but its own tools
```

Codex's own web search follows the run's `params.web_tools` (default `false`),
and only in `research` mode; `reason` mode never searches.

```yaml
engine: rlm
params:
  engine_params:
    max_iterations: 8
    max_depth: 1
    timeout: 1500
    isolate: true
    rates: [2.00, 12.00]  # $/M tokens in, out: the endpoint returns no price
```

This `rlm` engine is the one behind the ARC-AGI-2 and QNN numbers. It hands
the API key to its worker inside the sandbox, where the code the model writes
can read it, and it runs without the network jail. Give it a key scoped to the
run.

```yaml
engine: rlm_tools
params:
  engine_params:
    rlm_python: /path/to/venv/bin/python   # a python with the `rlms` package; this one by default
    max_iterations: 30
    max_depth: 1
    max_concurrent_subcalls: 4
    system_note: mechanism   # one sentence added to RLM's system prompt: actions are ```repl``` blocks
```

`rlm_tools` is the RLM behind the DiagnosisArena and ORCA-Bench numbers
(`106_med_dx_rlm.yaml`, `105_orca_published_rlm.yaml`). The benchmark's tools
are functions in its REPL, served from the harness, so its tool calls are on
the run's record like any other engine's. It runs only in the benchmark's
sandbox under the network jail: the jail's model proxy keeps the API key out
of the REPL, counts what RLM's model calls cost, and stops them at the task's
budget.

`toolloop` and `react` take `max_steps` (default `4`), the tool calls per
step before the model is asked to answer; `toolloop` also takes `model`, which
puts that engine on a model of its own.

**Two engines per run.** The deciding stages and the stage that builds and
tests artifacts can run on different engines. This is how the results above
were produced: the stages that explore, select and revise run on `toolloop`
with the run's model, and the local build-and-test loop runs on a second
engine or a cheaper model.

```yaml
engine: toolloop
model: gpt-5.6-terra
params:
  candidate_analysis_engine: codex            # or toolloop with another model
  candidate_analysis_engine_params:
    timeout: 2400
    isolate: true
```

```yaml
params:
  candidate_analysis_engine: toolloop
  candidate_analysis_engine_params:
    model: gpt-5.6-luna
```

**Comparing engines honestly.** `codex` and `rlm` bring their own shell and
file access on top of whatever the harness offers, and their model calls do
not pass through the harness's cache, so a run on either is not comparable to
one on `toolloop` and gets its own row. `probes: []` with the benchmark's
`isolate` is the usual setting for both.

### Benchmarks

| Name | Task | Get the data |
|:--|:--|:--|
| `med-dx` | DiagnosisArena: diagnose a patient by asking for history, examination, labs and imaging | `scripts/prepare_med_dx.py` |
| `orca-bench` | ORCA-Bench: find the root cause of a production incident | see *ORCA-Bench in the paper's setting* below |
| `arc-agi-1`, `arc-agi-2` | induce a grid rule from worked examples | `scripts/fetch_arc.sh` |
| `skydiscover` | rewrite a program so an evaluator scores it higher: the ADRS systems tasks and QNN circuit topology | `scripts/prepare_skydiscover.py --download --datasets` |
| `dockstring` | design a molecule that binds a protein target and stays drug-like | `uv pip install ".[dockstring]"` then `scripts/prepare_dockstring.py --download` |

Data lives under `data/<benchmark>/`, or wherever `SHELDON_DATA` points.

An ARC task is given as ARC Prize's own harness prompt
([arc-agi-benchmarking](https://github.com/arcprize/arc-agi-benchmarking), `system_prompt.txt`):
the training pairs and the test input as JSON grids, and "Respond in the format of the
training output examples". `benchmark_opts.prompt: rows` gives the earlier rendering
instead: grids as rows of digits, with an answer format that offers a `transform` program.

#### ORCA-Bench in the paper's setting

`configs/experiments/095_orca_published_codex.yaml` (Codex),
`096_orca_published_sheldon.yaml` (SHELDON), `105_orca_published_rlm.yaml`
(RLM) and `107_orca_published_react.yaml` (ReAct) run thirty incident tasks:
twenty-eight of the fifty tasks upstream publishes in the clear and two from
the Harbor Hub. Each task gets the minimal instruction, a sandboxed shell with
the demo source, and a telemetry stack of its own that serves the task's
snapshot and nothing recorded after it.

**Data.** Everything goes under `data/orca-bench/` (`$D` below, absolute).

```bash
D=$PWD/data/orca-bench; U=$D/upstream
git clone https://github.com/ORCA-bench/ORCA-bench.git $U     # verifier inputs, rubrics, schedule, pipeline
uv venv $D/.venv-upstream && uv pip install --python $D/.venv-upstream/bin/python \
    python-slugify openai python-dotenv pyyaml tabulate pandas scipy natsort "harbor>=0.20.0"
V=$D/.venv-upstream/bin/python; export PYTHONPATH=$U/src:$U
S=schedules/incident_schedule_share7d_n6_10day.json
```

The telemetry is upstream's snapshot image, unpacked to `$D/.src`: the demo
source, the OpenSearch snapshot repository and the Prometheus snapshots. With
Docker, `docker create orcabench/sre-otel-snapshot:data-0418-harbor-template`
and `docker cp <container>:/app/. $D/.src`; without it,
`scripts/orca_stage_apptainer.sh <images dir> $D/.src`. It is tens of GB.

The splits are built by upstream's own pipeline, run unmodified. The event
log it reads is not in the image and is rebuilt from the schedule and the
rubrics' fire times. `generate_answers.py` calls the judge model.

```bash
scripts/orca_events.py --schedule $U/$S --rubrics $U/share-2w/json --out $D/pipeline-data/events
mkdir -p $D/pipeline-data/prometheus && ln -sfn $D/.src/data/prometheus/snapshots $D/pipeline-data/prometheus/snapshots
ln -sfn $D/.src/opentelemetry-demo/src/flagd/demo.flagd.json $U/demo.flagd.json

# published: the fifty tasks in upstream's sampled_tasks.json
P=$D/pipeline-sampled; mkdir -p $P/json && cp $U/share-2w/json/*.json $P/json/
$V scripts/orca_sampled_questions.py --sampled $U/sampled_tasks.json --schedule $U/$S \
    --rubrics $U/share-2w/json --out $P
(cd $U && $V generate_task_specs.py -od $P -dd $D/pipeline-data \
    --config configs/harbor_tasks_v2_share2w.yaml -s $S -m gpt-5.4 -e high --seed 1 --force)
F="^($($V -c "import json;print('|'.join(k.replace('+','\\\\+') for k in json.load(open('$U/sampled_tasks.json'))))"))$"
(cd $U && $V generate_answers.py -od $P -dd $D/pipeline-data -m gpt-5.4 -e high --filter "$F" --concurrency 8)
scripts/orca_tasks_from_pipeline.py --pipeline $P --out $D --split published --only $U/sampled_tasks.json

# hub: the public dataset, which also carries the verifier the leaderboard grades with
REF=$(grep -o 'DATASET_REF = "[^"]*"' $U/leaderboard/src/leaderboard/core/hub.py | cut -d'"' -f2)
$D/.venv-upstream/bin/harbor datasets download "orca-bench/orca-bench@$REF" -o $D/hub
scripts/orca_tasks_from_hub.py --hub $D/hub/orca-bench --out $D --split hub

# the two hub tasks of the thirty, copied into the published split
scripts/orca_add_tasks.py --data $D --from hub --into published \
    --ids 38b393f4b9fee541,23c5cb27fee69d1e --rubrics $U/share-2w/json

scripts/build_faketime.sh $D/faketime                        # the clock library
```

**Stacks.** Each task's stack is OpenSearch, Prometheus, Jaeger and Grafana on
the task's snapshot, brought up before the agent starts and taken down after
scoring. A snapshot's OpenSearch data is restored once, by an OpenSearch no
agent is given, into `benchmark_opts.restored_data`; every task on that
snapshot starts from a copy, and its OpenSearch has no snapshot repository.
With Docker (`stack_backend: docker`) the images are the ones the demo pins;
build the demo's OpenSearch image once with
`docker build -t orca-opensearch:latest $D/.src/opentelemetry-demo/src/opensearch`.
Without Docker, `scripts/orca_stage_apptainer.sh <images dir>` builds what
`stack_backend: apptainer` needs, and the config names that directory as
`apptainer_images`. A stack takes about 4 GB of memory; `max_stacks` bounds
how many are up. Two runs on one machine need different `stack_workroot`
and, under apptainer, `port_base`.

```bash
scripts/orca_stack_check.py -c configs/experiments/095_orca_published_codex.yaml --restore      # restore the tasks' snapshots
scripts/orca_stack_check.py -c configs/experiments/095_orca_published_codex.yaml --task <id>    # bring one stack up and query it
```

**What differs from upstream.**

- *The harness.* Upstream runs a Harbor agent in a container. Here the
  methods and engines of this repository run on the host, with the agent's
  commands in a bubblewrap sandbox and, by default, a network jail that
  reaches the task's stack and the model and nothing else. With
  `network_jail: false` an agent's commands can reach every local port,
  other tasks' stacks included.
  One way round the jail remains: the agent holds Grafana's admin login, as
  upstream's instruction gives it, and Grafana will fetch from an address an
  admin names. Under apptainer a task's Grafana is started with no way to
  another machine, and can still reach other ports on its own; under Docker
  it is not restricted.
- *The instruction.* The minimal template makes one requirement, an incident
  report naming the root cause events, and keeps upstream's report
  conventions as context that is stated not to be a requirement. It adds one
  NOTE line, that the user may have met the problem at any point that day
  before or during the reported time, and under `fake_clock` one sentence
  saying which clock is the scenario's.
- *The clock.* Under `fake_clock` the agent's shell reads the task's current
  time. The telemetry servers' own clocks still read the real date.
- *Telemetry after the task's time.* Upstream mounts the whole six-day
  OpenSearch snapshot repository into the service the agent queries. Here it
  is not there.
- *Grading window.* Under `gold_window: stated`, the default, a gold fault
  that began after the latest moment the report can refer to is not graded:
  14 of the thirty tasks' 95 gold events. `gold_window: upstream` grades them
  all, and `scripts/orca_regrade_window.py` re-aggregates a run graded that
  way under the stated rule without calling the judge. The score detail lists
  what was dropped as `gold_dropped`.
- *A missing report.* Upstream grades the report file, so a missing file is an
  empty report. Here the agent's final reply is graded when it wrote no file,
  and `report_source` in the score detail says which was graded (`file` or
  `reply`). An empty file is the answer "no incident".
- *The hour.* Upstream's hour is a hard stop. Here a method's closing call is
  allowed to finish, so a task can end some minutes late.

The older `public` split (`011_orca_codex_upstream.yaml`) runs every task
against one shared stack and is not this setting.

### Read a run

Each run writes `runs/<benchmark>__<method>__<split>__<tag>__<hash>/` with its
config, predictions, scores and a full trace per task.

```bash
sheldon report                   # the table: scores, then what they cost
sheldon failures <run_id>        # the worst tasks, with trace paths
sheldon show <run_id> <task_id>  # one trace, rendered top to bottom
sheldon ui --open                # every run and trace, with the hypothesis state per task
sheldon log --serve              # every model call, prompt and reply in full
```

Model calls are cached on disk and runs resume, so re-running a config costs
nothing for work already done.

<details>
<summary><b>Repository layout</b></summary>
<br>

```
sheldon/
  core/           types, config, budget, LLM + cache, trace, sandbox, isolation
  benchmarks/     one module per benchmark; base.py is the contract
  methods/        sheldon/ (the method and its prompts), stage.py
  engines/        how one model step runs: toolloop, simple, react, codex, rlm, rlm_tools
  runner.py       async execution, resume, artifacts
  ui/             the trace console and the model-call log
  cli.py          ls / check / smoke / run / report / show / ui / log / failures
configs/          default.yaml and experiments/
scripts/          fetch and prepare benchmark data, re-score finished runs
```

</details>

> **Caution.** The Python sandbox and shell execute model-written code in a
> subprocess with a timeout. That is isolation, not a security boundary. Set
> `benchmark_opts.isolate: true` to run commands under bubblewrap where a
> benchmark supports it. Under bubblewrap a command sees the declared
> directories and none of the harness's environment; whether it also sees the
> network is `network_jail`.

<br>

## Citation

```bibtex
@article{joshi2026sheldon,
  title   = {{SHELDON}: Reasoning through Dual Search over Hypothesis and Observation Spaces},
  author  = {Joshi, Harshit and Shethia, Priyank and Lam, Monica S.},
  journal = {arXiv preprint arXiv:2610.18025},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.18025}
}
```

Released under the [MIT License](LICENSE).
