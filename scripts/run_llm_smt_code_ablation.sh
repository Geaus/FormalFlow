#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

: "${SILICONFLOW_API_KEY:?Set SILICONFLOW_API_KEY before running this script.}"

CONDA_ENV="${CONDA_ENV:-vllm}"
PYTHONPATH="${PYTHONPATH:-src}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-asc_ablation_llm_smt_code_1000}"
SAMPLES_PER_DATASET="${SAMPLES_PER_DATASET:-1000}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-random}"
SEED="${SEED:-42}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TIMEOUT="${TIMEOUT:-240}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-8}"
EXECUTOR="${EXECUTOR:-serial}"
CONCURRENCY="${CONCURRENCY:-1}"
OVERWRITE_FLAG="${OVERWRITE_FLAG:---overwrite}"

REQUIREMENTS=(
  "dataset/HSC/requirements.json"
  "dataset/TravelPlanner/requirements.json"
)

args=(
  python scripts/run_experiment.py
  --experiment-name "${EXPERIMENT_NAME}"
  --planner-mode ir
  --ablation llm_smt_code
  --constraint-source dataset_default
  --requirements "${REQUIREMENTS[@]}"
  --samples-per-dataset "${SAMPLES_PER_DATASET}"
  --sample-strategy "${SAMPLE_STRATEGY}"
  --seed "${SEED}"
  --executor "${EXECUTOR}"
  --concurrency "${CONCURRENCY}"
  --llm-provider siliconflow
  --model "${MODEL}"
  --max-tokens "${MAX_TOKENS}"
  --timeout "${TIMEOUT}"
  --request-interval "${REQUEST_INTERVAL}"
)

if [[ -n "${OVERWRITE_FLAG}" ]]; then
  args+=("${OVERWRITE_FLAG}")
fi

echo "Running LLM-generated SMT code ablation"
echo "Experiment: ${EXPERIMENT_NAME}"
echo "Samples per dataset: ${SAMPLES_PER_DATASET}"
echo "Request interval: ${REQUEST_INTERVAL}s"

conda run --no-capture-output -n "${CONDA_ENV}" env PYTHONPATH="${PYTHONPATH}" "${args[@]}"
