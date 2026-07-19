#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHONPATH=src python scripts/generate_temperature_paper_tables.py \
  --temperature-root outputs/temperature_baseline_comparison \
  --temperature 0.2 \
  --seeds 42 43 44 45 46 \
  --output-dir outputs/temperature_baseline_comparison/tables_paper
