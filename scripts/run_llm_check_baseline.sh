#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

: "${SILICONFLOW_API_KEY:?Set SILICONFLOW_API_KEY before running this script.}"

CONDA_ENV="${CONDA_ENV:-vllm}"
PYTHONPATH="${PYTHONPATH:-src}"

REQUIREMENTS=(
  "dataset/HSC/requirements.json"
  "dataset/TravelPlanner/requirements.json"
)

SAMPLES_PER_DATASET="${SAMPLES_PER_DATASET:-1000}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-random}"
SEED="${SEED:-42}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-baseline_llm_check_fair_${SAMPLES_PER_DATASET}}"

LLM_PROVIDER="${LLM_PROVIDER:-siliconflow}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
TEMPERATURE="${TEMPERATURE:-0}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TIMEOUT="${TIMEOUT:-180}"

CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-100000}"
RAG_TOP_K="${RAG_TOP_K:-20}"
MAX_REPAIRS="${MAX_REPAIRS:-1}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-8}"
OVERWRITE_FLAG="${OVERWRITE_FLAG:---overwrite}"

args=(
  python scripts/run_baseline.py
  --baseline llm_check
  --experiment-name "${EXPERIMENT_NAME}"
  --requirements "${REQUIREMENTS[@]}"
  --samples-per-dataset "${SAMPLES_PER_DATASET}"
  --sample-strategy "${SAMPLE_STRATEGY}"
  --seed "${SEED}"
  --llm-provider "${LLM_PROVIDER}"
  --model "${MODEL}"
  --temperature "${TEMPERATURE}"
  --max-tokens "${MAX_TOKENS}"
  --timeout "${TIMEOUT}"
  --candidate-limit "${CANDIDATE_LIMIT}"
  --rag-top-k "${RAG_TOP_K}"
  --max-repairs "${MAX_REPAIRS}"
  --request-interval "${REQUEST_INTERVAL}"
)

if [[ -n "${OVERWRITE_FLAG}" ]]; then
  args+=("${OVERWRITE_FLAG}")
fi

echo "Running LLM + SMT feedback baseline"
echo "EXPERIMENT_NAME=${EXPERIMENT_NAME}"
echo "SAMPLES_PER_DATASET=${SAMPLES_PER_DATASET}"
echo "REQUEST_INTERVAL=${REQUEST_INTERVAL}"
echo "MAX_REPAIRS=${MAX_REPAIRS}"
echo "MODEL=${MODEL}"

conda run -n "${CONDA_ENV}" env \
  SILICONFLOW_API_KEY="${SILICONFLOW_API_KEY}" \
  PYTHONPATH="${PYTHONPATH}" \
  "${args[@]}"
