# Scripts

Command-line entry points:

- data conversion;
- planning runs;
- evaluation;
- trajectory filtering;
- LLaMA-Factory SFT export.

## Planner

Run against an OpenAI-compatible Ollama/vLLM endpoint:

```bash
PYTHONPATH=src python scripts/run_planner.py \
  --requirements dataset/HSC/requirements.json \
  --index 8 \
  --base-url http://localhost:11434/v1 \
  --model llama3.1
```

Run through a built-in provider. SiliconFlow reads `SILICONFLOW_API_KEY` unless
`--api-key` is provided:

```bash
export SILICONFLOW_API_KEY=sk-...

PYTHONPATH=src python scripts/run_planner.py \
  --requirements dataset/HSC/requirements.json \
  --index 8 \
  --llm-provider siliconflow \
  --no-json-mode
```

Use `--mock-llm` for deterministic local smoke tests. Outputs are written under
`outputs/trajectories/` and `outputs/runs/` unless `--output-dir` is provided.

## End-to-end experiments

Run a named experiment over a small merged subset of HSC and TravelPlanner,
write outputs under the experiment name, and evaluate the produced runs:

```bash
PYTHONPATH=src python scripts/run_experiment.py \
  --experiment-name smoke_vllm_qwen3_8b \
  --llm-preset vllm-qwen3-8b \
  --samples-per-dataset 3 \
  --concurrency 2
```

The experiment output layout is:

```text
outputs/experiments/<experiment-name>/
  manifest.json
  requirements/combined_subset.json
  runs/
  trajectories/
  evaluation/metrics.json
  summary.json
```

Use `--mock-llm` for a local end-to-end smoke test without an endpoint.
