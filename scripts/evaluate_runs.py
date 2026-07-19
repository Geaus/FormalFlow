#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from asc.evaluation import evaluate_runs
from asc.schemas import load_requirements


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ASC planner runs with unified metrics.")
    parser.add_argument("--requirements", nargs="+", required=True, help="One or more unified requirements.json files.")
    parser.add_argument("--runs", nargs="+", required=True, help="Run JSON files or directories containing run JSON files.")
    parser.add_argument("--method", default="unknown", help="Method name to include in the metric output.")
    parser.add_argument("--output", help="Optional path to write the metric JSON.")
    args = parser.parse_args()

    requirements = []
    for path in args.requirements:
        requirements.extend(load_requirements(path))

    runs = [_load_json(path) for path in _run_files([Path(item) for item in args.runs])]
    result = {"results": evaluate_runs(requirements, runs, method=args.method)}

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


def _run_files(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(item for item in path.glob("*.json") if item.is_file()))
        else:
            files.append(path)
    return files


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object.")
    return data


if __name__ == "__main__":
    main()
