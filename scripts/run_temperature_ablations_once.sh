#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

: "${SILICONFLOW_API_KEY:?Set SILICONFLOW_API_KEY before running this script.}"

CONDA_ENV="${CONDA_ENV:-vllm}"
PYTHONPATH="${PYTHONPATH:-src}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/temperature_baseline_comparison/ablations}"

REQUIREMENTS=(
  "dataset/HSC/requirements.json"
  "dataset/TravelPlanner/requirements.json"
)

SAMPLES_PER_DATASET="${SAMPLES_PER_DATASET:-1000}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-random}"
SEEDS="${SEEDS:-42 43 44 45 46}"
TEMPERATURE="${TEMPERATURE:-0.2}"
TEMP_LABEL="${TEMPERATURE//./p}"
TEMP_LABEL="${TEMP_LABEL//-/m}"

LLM_PROVIDER="${LLM_PROVIDER:-siliconflow}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TIMEOUT="${TIMEOUT:-240}"

EXECUTOR="${EXECUTOR:-serial}"
CONCURRENCY="${CONCURRENCY:-1}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-8}"
EXPERIMENT_INTERVAL="${EXPERIMENT_INTERVAL:-30}"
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

run_ablation() {
  local seed="$1"
  local ablation="$2"
  local experiment_name="$3"
  local args=(
    python scripts/run_experiment.py
    --experiment-name "${experiment_name}"
    --output-root "${OUTPUT_ROOT}"
    --planner-mode ir
    --ablation "${ablation}"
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
    --request-interval "${REQUEST_INTERVAL}"
  )
  if [[ -n "${OVERWRITE_FLAG}" ]]; then
    args+=("${OVERWRITE_FLAG}")
  fi
  run_python "${args[@]}"
}

echo "Temperature 0.2 ablation runs"
echo "OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "SAMPLES_PER_DATASET=${SAMPLES_PER_DATASET}"
echo "SAMPLE_STRATEGY=${SAMPLE_STRATEGY}"
echo "SEEDS=${SEEDS}"
echo "TEMPERATURE=${TEMPERATURE}"
echo "MODEL=${MODEL}"
echo "REQUEST_INTERVAL=${REQUEST_INTERVAL}"
echo "EXPERIMENT_INTERVAL=${EXPERIMENT_INTERVAL}"

mkdir -p "${OUTPUT_ROOT}"

for seed in ${SEEDS}; do
  echo
  echo "############################################################"
  echo "Seed ${seed}"
  echo "############################################################"

  run_ablation "${seed}" "no_ir_repair" "asc_ablation_no_ir_repair_temp${TEMP_LABEL}_seed${seed}"
  sleep_between_experiments

  run_ablation "${seed}" "no_detailed_solver_feedback" "asc_ablation_no_detailed_solver_feedback_temp${TEMP_LABEL}_seed${seed}"
  sleep_between_experiments

  run_ablation "${seed}" "no_solver_verification" "asc_ablation_no_solver_verification_temp${TEMP_LABEL}_seed${seed}"
  sleep_between_experiments

  run_ablation "${seed}" "llm_smt_code" "asc_ablation_llm_smt_code_temp${TEMP_LABEL}_seed${seed}"
  sleep_between_experiments
done

echo
echo "Temperature ablations finished."
echo "Outputs: ${OUTPUT_ROOT}"
