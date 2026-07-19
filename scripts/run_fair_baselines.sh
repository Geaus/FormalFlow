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

LLM_PROVIDER="${LLM_PROVIDER:-siliconflow}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TIMEOUT="${TIMEOUT:-180}"

REQUEST_INTERVAL="${REQUEST_INTERVAL:-8}"
EXPERIMENT_INTERVAL="${EXPERIMENT_INTERVAL:-30}"
CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-100000}"
RAG_TOP_K="${RAG_TOP_K:-20}"
OVERWRITE_FLAG="${OVERWRITE_FLAG:---overwrite}"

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
    --llm-provider "${LLM_PROVIDER}"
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
  echo "SAMPLES_PER_DATASET=${SAMPLES_PER_DATASET}"
  echo "REQUEST_INTERVAL=${REQUEST_INTERVAL}"
  echo "RAG_TOP_K=${RAG_TOP_K}"
  echo "============================================================"
  conda run -n "${CONDA_ENV}" env PYTHONPATH="${PYTHONPATH}" "${args[@]}"
}

sleep_between_experiments() {
  if [[ "${EXPERIMENT_INTERVAL}" != "0" ]]; then
    echo
    echo "Sleeping ${EXPERIMENT_INTERVAL}s before next baseline..."
    sleep "${EXPERIMENT_INTERVAL}"
  fi
}

echo "Sequential fair baseline run"
echo "SAMPLES_PER_DATASET=${SAMPLES_PER_DATASET}"
echo "SAMPLE_STRATEGY=${SAMPLE_STRATEGY}"
echo "SEED=${SEED}"
echo "MODEL=${MODEL}"
echo "REQUEST_INTERVAL=${REQUEST_INTERVAL}"
echo "EXPERIMENT_INTERVAL=${EXPERIMENT_INTERVAL}"

run_baseline "direct" "baseline_direct_fair_${SAMPLES_PER_DATASET}"
sleep_between_experiments
run_baseline "rag" "baseline_rag_fair_${SAMPLES_PER_DATASET}"
sleep_between_experiments
run_baseline "workteam" "baseline_workteam_fair_${SAMPLES_PER_DATASET}"

echo
echo "Fair baseline experiments finished."
