#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

: "${SILICONFLOW_API_KEY:?Set SILICONFLOW_API_KEY before running this script.}"

CONDA_ENV="${CONDA_ENV:-vllm}"
PYTHONPATH="${PYTHONPATH:-src}"

SAMPLES_PER_DATASET="${SAMPLES_PER_DATASET:-1000}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-random}"
SEED="${SEED:-42}"

LLM_PROVIDER="${LLM_PROVIDER:-siliconflow}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TIMEOUT="${TIMEOUT:-240}"

REQUEST_INTERVAL="${REQUEST_INTERVAL:-12}"
CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-100000}"
RAG_TOP_K="${RAG_TOP_K:-20}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-baseline_workteam_new_1000}"
OVERWRITE_FLAG="${OVERWRITE_FLAG:---overwrite}"

REQUIREMENTS=(
  "dataset/HSC/requirements.json"
  "dataset/TravelPlanner/requirements.json"
)

args=(
  python scripts/run_baseline.py
  --baseline workteam
  --experiment-name "${EXPERIMENT_NAME}"
  --requirements "${REQUIREMENTS[@]}"
  --samples-per-dataset "${SAMPLES_PER_DATASET}"
  --sample-strategy "${SAMPLE_STRATEGY}"
  --seed "${SEED}"
  --llm-provider "${LLM_PROVIDER}"
  --model "${MODEL}"
  --max-tokens "${MAX_TOKENS}"
  --timeout "${TIMEOUT}"
  --candidate-limit "${CANDIDATE_LIMIT}"
  --rag-top-k "${RAG_TOP_K}"
  --request-interval "${REQUEST_INTERVAL}"
)

if [[ -n "${OVERWRITE_FLAG}" ]]; then
  args+=("${OVERWRITE_FLAG}")
fi

echo "Running enhanced WorkTeam baseline"
echo "EXPERIMENT_NAME=${EXPERIMENT_NAME}"
echo "SAMPLES_PER_DATASET=${SAMPLES_PER_DATASET}"
echo "SAMPLE_STRATEGY=${SAMPLE_STRATEGY}"
echo "SEED=${SEED}"
echo "MODEL=${MODEL}"
echo "TIMEOUT=${TIMEOUT}"
echo "REQUEST_INTERVAL=${REQUEST_INTERVAL}"
echo "RAG_TOP_K=${RAG_TOP_K}"

conda run -n "${CONDA_ENV}" env PYTHONPATH="${PYTHONPATH}" "${args[@]}"
