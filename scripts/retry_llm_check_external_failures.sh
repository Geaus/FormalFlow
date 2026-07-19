#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

: "${SILICONFLOW_API_KEY:?Set SILICONFLOW_API_KEY before running this script.}"

CONDA_ENV="${CONDA_ENV:-vllm}"
PYTHONPATH="${PYTHONPATH:-src}"

SOURCE_EXPERIMENT="${SOURCE_EXPERIMENT:-baseline_llm_check_fair_1000}"
RETRY_EXPERIMENT="${RETRY_EXPERIMENT:-${SOURCE_EXPERIMENT}_retry_external}"
MERGED_EXPERIMENT="${MERGED_EXPERIMENT:-${SOURCE_EXPERIMENT}_merged}"

SOURCE_DIR="outputs/baselines/${SOURCE_EXPERIMENT}"
RETRY_DIR="outputs/baselines/${RETRY_EXPERIMENT}"
MERGED_DIR="outputs/baselines/${MERGED_EXPERIMENT}"
RETRY_REQUIREMENTS="${RETRY_REQUIREMENTS:-outputs/baselines/${SOURCE_EXPERIMENT}/requirements/retry_external_failures.json}"

export SOURCE_DIR RETRY_DIR MERGED_DIR RETRY_REQUIREMENTS

LLM_PROVIDER="${LLM_PROVIDER:-siliconflow}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
TEMPERATURE="${TEMPERATURE:-0}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TIMEOUT="${TIMEOUT:-240}"

CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-100000}"
RAG_TOP_K="${RAG_TOP_K:-20}"
MAX_REPAIRS="${MAX_REPAIRS:-1}"
REQUEST_INTERVAL="${REQUEST_INTERVAL:-20}"
OVERWRITE_RETRY_FLAG="${OVERWRITE_RETRY_FLAG:---overwrite}"

echo "Preparing retry set from ${SOURCE_DIR}"

PYTHONPATH="${PYTHONPATH}" python - <<'PY'
import json
import os
from pathlib import Path

from asc.schemas import load_requirements

source_dir = Path(os.environ["SOURCE_DIR"])
retry_requirements = Path(os.environ["RETRY_REQUIREMENTS"])

all_requirements = []
for path in ["dataset/HSC/requirements.json", "dataset/TravelPlanner/requirements.json"]:
    all_requirements.extend(load_requirements(path))
by_id = {item.id: item for item in all_requirements}

retry_ids = []
for path in sorted((source_dir / "trajectories").glob("*.json")):
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    run = raw.get("final") if isinstance(raw.get("final"), dict) else raw
    if run.get("dataset") != "TravelPlanner":
        continue
    error = run.get("error") or ""
    low = error.lower()
    is_external = (
        "ratelimiterror" in error
        or "rate limit" in low
        or "tpm limit" in low
        or "apiconnectionerror" in error
        or "timeout" in low
        or "timed out" in low
    )
    if is_external and run.get("requirement_id") in by_id:
        retry_ids.append(run["requirement_id"])

items = [by_id[item_id].to_dict() for item_id in retry_ids]
retry_requirements.parent.mkdir(parents=True, exist_ok=True)
retry_requirements.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"retry_ids={len(retry_ids)}")
print(f"retry_requirements={retry_requirements}")
PY

RETRY_COUNT="$(PYTHONPATH="${PYTHONPATH}" python - <<'PY'
import json
import os
from pathlib import Path
path = Path(os.environ["RETRY_REQUIREMENTS"])
print(len(json.loads(path.read_text(encoding="utf-8"))))
PY
)"

if [[ "${RETRY_COUNT}" == "0" ]]; then
  echo "No external failures to retry."
  exit 0
fi

args=(
  python scripts/run_baseline.py
  --baseline llm_check
  --experiment-name "${RETRY_EXPERIMENT}"
  --requirements "${RETRY_REQUIREMENTS}"
  --all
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

if [[ -n "${OVERWRITE_RETRY_FLAG}" ]]; then
  args+=("${OVERWRITE_RETRY_FLAG}")
fi

echo "Retrying ${RETRY_COUNT} external failures"
echo "RETRY_EXPERIMENT=${RETRY_EXPERIMENT}"
echo "REQUEST_INTERVAL=${REQUEST_INTERVAL}"
echo "TIMEOUT=${TIMEOUT}"

conda run -n "${CONDA_ENV}" env \
  SILICONFLOW_API_KEY="${SILICONFLOW_API_KEY}" \
  PYTHONPATH="${PYTHONPATH}" \
  "${args[@]}"

echo "Merging source and retry results into ${MERGED_DIR}"

rm -rf "${MERGED_DIR}"
mkdir -p "${MERGED_DIR}"
cp -R "${SOURCE_DIR}/." "${MERGED_DIR}/"

PYTHONPATH="${PYTHONPATH}" python - <<'PY'
import json
import os
import shutil
from pathlib import Path

from asc.evaluation import evaluate_runs
from asc.schemas import load_requirements

source_dir = Path(os.environ["SOURCE_DIR"])
retry_dir = Path(os.environ["RETRY_DIR"])
merged_dir = Path(os.environ["MERGED_DIR"])
merged_name = Path(os.environ["MERGED_DIR"]).name

retry_runs = {}
for path in sorted((retry_dir / "trajectories").glob("*.json")):
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    run = raw.get("final") if isinstance(raw.get("final"), dict) else raw
    rid = run.get("requirement_id")
    if rid:
        retry_runs[rid] = path

replaced = 0
for path in sorted((merged_dir / "trajectories").glob("*.json")):
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    run = raw.get("final") if isinstance(raw.get("final"), dict) else raw
    rid = run.get("requirement_id")
    if rid in retry_runs:
        path.unlink()
        shutil.copy2(retry_runs[rid], merged_dir / "trajectories" / retry_runs[rid].name)
        replaced += 1

if (merged_dir / "runs").exists():
    shutil.rmtree(merged_dir / "runs")
shutil.copytree(merged_dir / "trajectories", merged_dir / "runs")

requirements = []
for path in ["dataset/HSC/requirements.json", "dataset/TravelPlanner/requirements.json"]:
    requirements.extend(load_requirements(path))
runs = []
for path in sorted((merged_dir / "trajectories").glob("*.json")):
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    runs.append(raw.get("final") if isinstance(raw.get("final"), dict) else raw)

metrics = {"results": evaluate_runs(requirements, runs, method=merged_name)}
(merged_dir / "evaluation").mkdir(parents=True, exist_ok=True)
(merged_dir / "evaluation" / "metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)

summary_path = merged_dir / "summary.json"
summary = {}
if summary_path.exists():
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
summary.update(
    {
        "experiment_name": merged_name,
        "source_experiment": source_dir.name,
        "retry_experiment": retry_dir.name,
        "merged_replacements": replaced,
        "num_runs": len(runs),
        "num_success": sum(1 for run in runs if run.get("success")),
        "metrics": metrics["results"],
    }
)
summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print(f"replaced={replaced}")
print(f"merged_metrics={merged_dir / 'evaluation' / 'metrics.json'}")
PY

echo "Done."
echo "Merged experiment: ${MERGED_DIR}"
