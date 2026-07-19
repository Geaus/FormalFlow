#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

: "${SILICONFLOW_API_KEY:?Set SILICONFLOW_API_KEY before running this script.}"

CONDA_ENV="${CONDA_ENV:-vllm}"
PYTHONPATH="${PYTHONPATH:-src}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/temperature_baseline_comparison}"

REQUIREMENTS=(
  "dataset/HSC/requirements.json"
  "dataset/TravelPlanner/requirements.json"
)

SAMPLES_PER_DATASET="${SAMPLES_PER_DATASET:-100}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-random}"
SEEDS="${SEEDS:-42 43 44 45 46}"
TEMPERATURE="${TEMPERATURE:-0.2}"
TEMP_LABEL="${TEMPERATURE//./p}"
TEMP_LABEL="${TEMP_LABEL//-/m}"

LLM_PROVIDER="${LLM_PROVIDER:-siliconflow}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TIMEOUT="${TIMEOUT:-180}"

EXECUTOR="${EXECUTOR:-serial}"
CONCURRENCY="${CONCURRENCY:-1}"
FORMALFLOW_REQUEST_INTERVAL="${FORMALFLOW_REQUEST_INTERVAL:-8}"
BASELINE_REQUEST_INTERVAL="${BASELINE_REQUEST_INTERVAL:-8}"
EXPERIMENT_INTERVAL="${EXPERIMENT_INTERVAL:-30}"

CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-100000}"
RAG_TOP_K="${RAG_TOP_K:-20}"
MAX_REPAIRS="${MAX_REPAIRS:-1}"
OVERWRITE_FLAG="${OVERWRITE_FLAG:---overwrite}"

run_python() {
  echo
  echo "============================================================"
  echo "Running: $*"
  echo "============================================================"
  conda run --no-capture-output -n "${CONDA_ENV}" env PYTHONPATH="${PYTHONPATH}" "$@"
}

sleep_between_experiments() {
  if [[ "${EXPERIMENT_INTERVAL}" != "0" ]]; then
    echo
    echo "Sleeping ${EXPERIMENT_INTERVAL}s before next experiment..."
    sleep "${EXPERIMENT_INTERVAL}"
  fi
}

run_formalflow() {
  local seed="$1"
  local experiment_name="formalflow_temp${TEMP_LABEL}_seed${seed}"
  local args=(
    python scripts/run_experiment.py
    --experiment-name "${experiment_name}"
    --output-root "${OUTPUT_ROOT}/experiments"
    --planner-mode ir
    --constraint-source dataset_default
    --requirements "${REQUIREMENTS[@]}"
    --samples-per-dataset "${SAMPLES_PER_DATASET}"
    --sample-strategy "${SAMPLE_STRATEGY}"
    --seed "${seed}"
    --executor "${EXECUTOR}"
    --concurrency "${CONCURRENCY}"
    --llm-provider "${LLM_PROVIDER}"
    --model "${MODEL}"
    --temperature "${TEMPERATURE}"
    --max-tokens "${MAX_TOKENS}"
    --timeout "${TIMEOUT}"
    --request-interval "${FORMALFLOW_REQUEST_INTERVAL}"
  )
  if [[ -n "${OVERWRITE_FLAG}" ]]; then
    args+=("${OVERWRITE_FLAG}")
  fi
  run_python "${args[@]}"
}

run_baseline() {
  local seed="$1"
  local baseline="$2"
  local prefix="$3"
  local experiment_name="${prefix}_temp${TEMP_LABEL}_seed${seed}"
  local args=(
    python scripts/run_baseline.py
    --baseline "${baseline}"
    --experiment-name "${experiment_name}"
    --output-root "${OUTPUT_ROOT}/baselines"
    --requirements "${REQUIREMENTS[@]}"
    --samples-per-dataset "${SAMPLES_PER_DATASET}"
    --sample-strategy "${SAMPLE_STRATEGY}"
    --seed "${seed}"
    --candidate-limit "${CANDIDATE_LIMIT}"
    --rag-top-k "${RAG_TOP_K}"
    --max-repairs "${MAX_REPAIRS}"
    --request-interval "${BASELINE_REQUEST_INTERVAL}"
    --temperature "${TEMPERATURE}"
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
}

echo "Temperature baseline comparison"
echo "OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "SAMPLES_PER_DATASET=${SAMPLES_PER_DATASET}"
echo "SAMPLE_STRATEGY=${SAMPLE_STRATEGY}"
echo "SEEDS=${SEEDS}"
echo "TEMPERATURE=${TEMPERATURE}"
echo "MODEL=${MODEL}"
echo "FORMALFLOW_REQUEST_INTERVAL=${FORMALFLOW_REQUEST_INTERVAL}"
echo "BASELINE_REQUEST_INTERVAL=${BASELINE_REQUEST_INTERVAL}"
echo "EXPERIMENT_INTERVAL=${EXPERIMENT_INTERVAL}"

mkdir -p "${OUTPUT_ROOT}/experiments" "${OUTPUT_ROOT}/baselines" "${OUTPUT_ROOT}/tables"

for seed in ${SEEDS}; do
  echo
  echo "############################################################"
  echo "Seed ${seed}"
  echo "############################################################"

  run_formalflow "${seed}"
  sleep_between_experiments

  run_baseline "${seed}" "greedy" "baseline_greedy"
  sleep_between_experiments

  run_baseline "${seed}" "direct" "baseline_direct"
  sleep_between_experiments

  run_baseline "${seed}" "rag" "baseline_rag"
  sleep_between_experiments

  run_baseline "${seed}" "workteam" "baseline_workteam"
  sleep_between_experiments

  run_baseline "${seed}" "llm_check" "baseline_llm_check"
  sleep_between_experiments
done

run_python \
  python scripts/generate_temperature_baseline_table.py \
  --output-root "${OUTPUT_ROOT}" \
  --temperature "${TEMPERATURE}" \
  --seeds ${SEEDS}

echo
echo "Temperature baseline comparison finished."
echo "Outputs: ${OUTPUT_ROOT}"
