#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

: "${SILICONFLOW_API_KEY:?Set SILICONFLOW_API_KEY before running this script.}"

CONDA_ENV="${CONDA_ENV:-vllm}"
PYTHONPATH="${PYTHONPATH:-src}"
SAMPLES_PER_DATASET="${SAMPLES_PER_DATASET:-1000}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-random}"
SEED="${SEED:-42}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-15}"
CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-100000}"
RAG_TOP_K="${RAG_TOP_K:-10}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TIMEOUT="${TIMEOUT:-180}"
OVERWRITE_FLAG="${OVERWRITE_FLAG:---overwrite}"

REQUIREMENTS=(
  "dataset/HSC/requirements.json"
  "dataset/TravelPlanner/requirements.json"
)

run_baseline() {
  local baseline="$1"
  local experiment_name="$2"
  local args=(
    python scripts/run_baseline.py
    --baseline "${baseline}"
    --experiment-name "${experiment_name}"
    --requirements "${REQUIREMENTS[@]}"
    --samples-per-dataset "${SAMPLES_PER_DATASET}"
    --sample-strategy "${SAMPLE_STRATEGY}"
    --seed "${SEED}"
    --candidate-limit "${CANDIDATE_LIMIT}"
    --rag-top-k "${RAG_TOP_K}"
    --request-interval "${REQUEST_INTERVAL}"
    --llm-provider siliconflow
    --model "${MODEL}"
    --max-tokens "${MAX_TOKENS}"
    --timeout "${TIMEOUT}"
  )
  if [[ -n "${OVERWRITE_FLAG}" ]]; then
    args+=("${OVERWRITE_FLAG}")
  fi
  echo
  echo "============================================================"
  echo "Running ${baseline}: ${experiment_name}"
  echo "REQUEST_INTERVAL=${REQUEST_INTERVAL}"
  echo "============================================================"
  conda run -n "${CONDA_ENV}" env PYTHONPATH="${PYTHONPATH}" "${args[@]}"
}

run_baseline "direct" "baseline_direct_fair_${SAMPLES_PER_DATASET}_retry"
run_baseline "rag" "baseline_rag_fair_${SAMPLES_PER_DATASET}_retry"
