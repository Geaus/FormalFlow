# FormalFlow

FormalFlow is an LLM-guided formal solving framework for constrained planning.
The LLM translates a natural-language request into a structured intermediate
representation (IR): planning structure, resource roles, objectives, and
constraints. FormalFlow then compiles that IR into an SMT problem and invokes
the solver to compute the actual resource assignment or itinerary. The SMT
solver is therefore not merely a post-hoc verifier: it is the component that
searches the feasible space and constructs the final plan.

If the IR is malformed or the encoded problem is unsatisfiable, FormalFlow
returns structured parser/solver diagnostics to the LLM, repairs the model, and
solves again. A final independent constraint check guards the solver-to-output
translation.

The repository currently supports two domains through one unified requirement
format:

- **HSC**: AI service composition with functional and QoS constraints.
- **TravelPlanner**: multi-day itinerary planning with budget, transportation,
  accommodation, cuisine, and other constraints.

The Python package and command-line code retain the internal module name `asc`.

## How FormalFlow works

```text
natural-language requirement + candidate resources
                    |
                    v
        LLM produces formal planning IR
                    |
                    v
     compile IR into variables and constraints
                    |
                    v
 SMT solver searches and constructs a complete plan
          |                         |
         SAT                      UNSAT/error
          |                         |
          v                         v
 final constraint check       diagnostics to LLM
          |                         |
          v                         +---- repair IR and solve again
 executable resource assignment / itinerary
```

Every dataset is converted to the same high-level contract:

```text
query + constraints + candidate_sets + task_structure -> steps
```

The framework records IR attempts, solver models, satisfiability results,
diagnostics, repairs, final plans, and evaluation summaries. Runtime artifacts
are written under `outputs/` and are intentionally excluded from version
control.

## Installation

FormalFlow requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For development and tests:

```bash
pip install -e ".[dev]"
pytest
```

## Datasets

The repository includes converted `requirements.json` files so the examples can
run immediately. The original datasets are not redistributed. Download them
from their upstream repositories and place them under each dataset's ignored
`source/` directory when you need to reproduce the conversion.

### HSC

Upstream repository: [wangxiaohit/HSC](https://github.com/wangxiaohit/HSC)

Clone HSC into a temporary directory and copy the four input JSON files:

```bash
git clone https://github.com/wangxiaohit/HSC.git /tmp/HSC
mkdir -p dataset/HSC/source

find /tmp/HSC -name requirements.json -exec cp {} dataset/HSC/source/requirements.json \;
find /tmp/HSC -name workflow.json -exec cp {} dataset/HSC/source/workflow.json \;
find /tmp/HSC -name normalized_model.json -exec cp {} dataset/HSC/source/normalized_model.json \;
find /tmp/HSC -name best_solution.json -exec cp {} dataset/HSC/source/best_solution.json \;
```

If the upstream layout contains more than one file with one of these names,
copy the dataset files manually instead of using `find`. The expected layout is:

```text
dataset/HSC/source/
  requirements.json
  workflow.json
  normalized_model.json
  best_solution.json
```

Convert the source data to FormalFlow's internal format:

```bash
PYTHONPATH=src python dataset/HSC/scripts/convert_to_unified.py \
  --base-dir dataset/HSC/source \
  --output dataset/HSC/requirements.json \
  --top-k 50
```

Use `--filter-infeasible` to discard requirements whose compact candidate sets
cannot satisfy the hard constraints. This is considerably slower on the full
dataset.

### TravelPlanner

Upstream repository:
[OSU-NLP-Group/TravelPlanner](https://github.com/OSU-NLP-Group/TravelPlanner)

The conversion uses the public train and validation query files together with
their reference-information files. Obtain these files from the upstream
repository/dataset release and arrange them as follows:

```text
dataset/TravelPlanner/source/
  train.csv
  train_ref_info.jsonl
  validation.csv
  validation_ref_info.jsonl
```

For example, after cloning the upstream repository, copy the corresponding
files from its dataset/database directories:

```bash
git clone https://github.com/OSU-NLP-Group/TravelPlanner.git /tmp/TravelPlanner
mkdir -p dataset/TravelPlanner/source

# Locate the release files if the upstream layout changes:
find /tmp/TravelPlanner -name 'train.csv' -o -name 'train_ref_info.jsonl' \
  -o -name 'validation.csv' -o -name 'validation_ref_info.jsonl'

# Copy each located file into dataset/TravelPlanner/source/.
```

Then run:

```bash
PYTHONPATH=src python dataset/TravelPlanner/scripts/convert_travelplanner_to_unified.py \
  --data-dir dataset/TravelPlanner/source \
  --output dataset/TravelPlanner/requirements.json \
  --splits train validation
```

The full TravelPlanner database and official evaluator are only needed for the
upstream tool environment or official evaluation; FormalFlow's unified
conversion uses the four files listed above.

More details are available in
[`dataset/HSC/README.md`](dataset/HSC/README.md) and
[`dataset/TravelPlanner/README.md`](dataset/TravelPlanner/README.md).

## Quick start

Run a local smoke test without an LLM server:

```bash
PYTHONPATH=src python scripts/run_planner.py \
  --requirements dataset/TravelPlanner/requirements.json \
  --index 0 \
  --mock-llm
```

Run against an OpenAI-compatible endpoint:

```bash
PYTHONPATH=src python scripts/run_planner.py \
  --requirements dataset/HSC/requirements.json \
  --index 8 \
  --base-url http://localhost:11434/v1 \
  --model llama3.1
```

FormalFlow can target Ollama, vLLM, or another OpenAI-compatible
chat-completion server by changing `--base-url`, `--model`, and `--api-key`.
Built-in providers can also be selected with `--llm-provider`.

For example, with SiliconFlow:

```bash
export SILICONFLOW_API_KEY=sk-...

PYTHONPATH=src python scripts/run_experiment.py \
  --experiment-name travel_siliconflow_smoke \
  --requirements dataset/TravelPlanner/requirements.json \
  --samples-per-dataset 1 \
  --planner-mode ir \
  --llm-provider siliconflow \
  --no-json-mode
```

## Repository layout

```text
dataset/            Converted inputs, dataset documentation, conversion scripts
prompts/            Planner and baseline prompt templates
scripts/            Planning, experiment, evaluation, and reporting entry points
src/asc/            FormalFlow Python implementation
tests/              Unit and integration tests
outputs/            Local runs, trajectories, tables, and reports (ignored)
```

Core modules under `src/asc/` include:

- `planner/`: IR generation, grounding, solver orchestration, and repair;
- `smt/`: domain encodings, SMT-based plan construction, and final checking;
- `baselines/`: direct, greedy, retrieval, and multi-agent baselines;
- `evaluation/`: shared and domain-specific metrics;
- `trajectory/`: step-level run recording;
- `llm/`: OpenAI-compatible model clients.

## Evaluation

Shared metrics include output validity, step completeness, candidate grounding,
hard-constraint pass rates, and final pass rate. HSC additionally evaluates
functional matches and QoS constraints; TravelPlanner evaluates budget,
transportation, accommodation, cuisine, route grounding, and itinerary
completeness.

Use `scripts/evaluate_runs.py` and the reporting scripts in `scripts/` to
evaluate locally generated outputs.

## Data and generated-artifact policy

The following are deliberately not committed:

- original HSC and TravelPlanner source files (`dataset/*/source/`);
- experiment outputs, trajectories, tables, reports, and checkpoints;
- downloaded models and generated embedding indexes;
- Python caches, virtual environments, and local secrets.

Do not force-add upstream dataset files unless their licenses explicitly permit
redistribution. Generated unified files can be reproduced with the commands
above.
