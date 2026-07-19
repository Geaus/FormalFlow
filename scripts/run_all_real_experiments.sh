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

SAMPLES_PER_DATASET="${SAMPLES_PER_DATASET:-50}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-random}"
SEED="${SEED:-42}"

LLM_PROVIDER="${LLM_PROVIDER:-siliconflow}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TIMEOUT="${TIMEOUT:-180}"

EXECUTOR="${EXECUTOR:-serial}"
CONCURRENCY="${CONCURRENCY:-1}"
ASC_REQUEST_INTERVAL="${ASC_REQUEST_INTERVAL:-0}"
BASELINE_REQUEST_INTERVAL="${BASELINE_REQUEST_INTERVAL:-8}"
EXPERIMENT_INTERVAL="${EXPERIMENT_INTERVAL:-30}"

# Large default means TravelPlanner baselines try to expose every candidate.
# HSC LLM baselines use query/global-catalog retrieval and do not expose oracle candidate_sets.
CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-100000}"
RAG_TOP_K="${RAG_TOP_K:-10}"

OVERWRITE_FLAG="${OVERWRITE_FLAG:---overwrite}"

run_python() {
  echo
  echo "============================================================"
  echo "Running: $*"
  echo "============================================================"
  conda run -n "${CONDA_ENV}" env PYTHONPATH="${PYTHONPATH}" "$@"
}

run_asc() {
  local experiment_name="$1"
  local ablation="$2"
  local args=(
    python scripts/run_experiment.py
    --experiment-name "${experiment_name}"
    --planner-mode ir
    --constraint-source dataset_default
    --requirements "${REQUIREMENTS[@]}"
    --samples-per-dataset "${SAMPLES_PER_DATASET}"
    --sample-strategy "${SAMPLE_STRATEGY}"
    --seed "${SEED}"
    --executor "${EXECUTOR}"
    --concurrency "${CONCURRENCY}"
    --llm-provider "${LLM_PROVIDER}"
    --model "${MODEL}"
    --max-tokens "${MAX_TOKENS}"
    --timeout "${TIMEOUT}"
    --request-interval "${ASC_REQUEST_INTERVAL}"
  )
  if [[ "${ablation}" != "none" ]]; then
    args+=(--ablation "${ablation}")
  fi
  if [[ -n "${OVERWRITE_FLAG}" ]]; then
    args+=("${OVERWRITE_FLAG}")
  fi
  run_python "${args[@]}"
}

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
    --request-interval "${BASELINE_REQUEST_INTERVAL}"
  )
  if [[ "${baseline}" != "greedy" ]]; then
    args+=(
      --llm-provider "${LLM_PROVIDER}"
      --model "${MODEL}"
      --max-tokens "${MAX_TOKENS}"
      --timeout "${TIMEOUT}"
    )
  fi
  if [[ -n "${OVERWRITE_FLAG}" ]]; then
    args+=("${OVERWRITE_FLAG}")
  fi
  run_python "${args[@]}"
  sleep_between_experiments
}

sleep_between_experiments() {
  if [[ "${EXPERIMENT_INTERVAL}" != "0" ]]; then
    echo
    echo "Sleeping ${EXPERIMENT_INTERVAL}s before next experiment..."
    sleep "${EXPERIMENT_INTERVAL}"
  fi
}

echo "Sequential experiment run"
echo "SAMPLES_PER_DATASET=${SAMPLES_PER_DATASET}"
echo "SAMPLE_STRATEGY=${SAMPLE_STRATEGY}"
echo "SEED=${SEED}"
echo "MODEL=${MODEL}"
echo "CANDIDATE_LIMIT=${CANDIDATE_LIMIT}"
echo "ASC_REQUEST_INTERVAL=${ASC_REQUEST_INTERVAL}"
echo "BASELINE_REQUEST_INTERVAL=${BASELINE_REQUEST_INTERVAL}"
echo "EXPERIMENT_INTERVAL=${EXPERIMENT_INTERVAL}"

run_asc "asc_full_dataset_default_${SAMPLES_PER_DATASET}" "none"
run_asc "asc_ablation_no_ir_repair_${SAMPLES_PER_DATASET}" "no_ir_repair"
run_asc "asc_ablation_no_detailed_solver_feedback_${SAMPLES_PER_DATASET}" "no_detailed_solver_feedback"
run_asc "asc_ablation_no_solver_verification_${SAMPLES_PER_DATASET}" "no_solver_verification"
run_asc "asc_ablation_llm_smt_code_${SAMPLES_PER_DATASET}" "llm_smt_code"

run_baseline "direct" "baseline_direct_fair_${SAMPLES_PER_DATASET}"
run_baseline "rag" "baseline_rag_fair_${SAMPLES_PER_DATASET}"
run_baseline "workteam" "baseline_workteam_fair_${SAMPLES_PER_DATASET}"
run_baseline "greedy" "baseline_greedy_global_${SAMPLES_PER_DATASET}"

echo
echo "All experiments finished."
