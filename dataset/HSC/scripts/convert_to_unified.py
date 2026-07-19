#!/usr/bin/env python3
"""Convert HSC into the unified constrained-planning format.

The generated file is written to unified/requirements.json by default so the
original HSC/requirements.json is never overwritten.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from asc.schemas import Requirement
from asc.smt import ConstraintChecker


METRIC_MAP = {
    "average number of downloads": ("normalized_downloads", ">"),
    "average number of likes": ("normalized_likes", ">"),
    "average response time": ("normalized_response_times", "<"),
    "average waiting time": ("normalized_waiting_times", "<"),
    "reliability": ("reliabilities", ">"),
    "successability": ("successabilities", ">"),
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def service_quality(service: dict[str, Any]) -> float:
    """A neutral ranking score used only to keep candidate lists compact."""
    return (
        float(service.get("normalized_downloads", 0.0))
        + float(service.get("normalized_likes", 0.0))
        + float(service.get("reliabilities", 0.0))
        + float(service.get("successabilities", 0.0))
        + (1.0 - float(service.get("normalized_response_times", 1.0)))
        + (1.0 - float(service.get("normalized_waiting_times", 1.0)))
    )


def make_hard_constraints(cons: dict[str, Any]) -> list[dict[str, Any]]:
    constraints = []
    for metric, raw_value in cons.items():
        value = float(raw_value)
        if value == 0:
            continue
        field, operator = METRIC_MAP[metric]
        constraints.append(
            {
                "metric": metric,
                "field": field,
                "operator": operator,
                "value": value,
                "scope": "plan_average",
            }
        )
    return constraints


def flatten_workflow(flow: list[list[str]]) -> list[dict[str, Any]]:
    tasks = []
    for stage_idx, stage in enumerate(flow, start=1):
        for task_idx, required_function in enumerate(stage, start=1):
            task_id = f"stage_{stage_idx}_task_{task_idx}"
            tasks.append(
                {
                    "step_id": task_id,
                    "stage_id": f"stage_{stage_idx}",
                    "step_type": "service_selection",
                    "required_function": required_function,
                    "candidate_set_id": task_id,
                }
            )
    return tasks


def compact_service(resource_id: int, service: dict[str, Any]) -> dict[str, Any]:
    return {
        "resource_id": resource_id,
        "name": service["service_name"],
        "function": service["function"],
        "attributes": {
            "normalized_downloads": service["normalized_downloads"],
            "normalized_likes": service["normalized_likes"],
            "normalized_response_times": service["normalized_response_times"],
            "normalized_waiting_times": service["normalized_waiting_times"],
            "reliabilities": service["reliabilities"],
            "successabilities": service["successabilities"],
        },
    }


def build_candidates(
    required_function: str,
    models_by_function: dict[str, list[tuple[int, dict[str, Any]]]],
    gold_resource_id: int | None,
    top_k: int,
) -> list[dict[str, Any]]:
    ranked = sorted(
        models_by_function.get(required_function, []),
        key=lambda item: service_quality(item[1]),
        reverse=True,
    )
    selected = ranked[:top_k]
    if gold_resource_id is not None and all(idx != gold_resource_id for idx, _ in selected):
        gold = next(
            (item for item in models_by_function.get(required_function, []) if item[0] == gold_resource_id),
            None,
        )
        if gold is not None:
            selected.append(gold)
    return [compact_service(idx, service) for idx, service in selected]


def convert(base_dir: Path, output: Path, top_k: int, filter_infeasible: bool = False) -> dict[str, Any]:
    requirements = load_json(base_dir / "requirements.json")
    workflows = load_json(base_dir / "workflow.json")
    models = load_json(base_dir / "normalized_model.json")
    best_solutions = load_json(base_dir / "best_solution.json")
    checker = ConstraintChecker()

    best_by_req = {item["req_number"]: item for item in best_solutions}
    models_by_function: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, model in enumerate(models):
        models_by_function[model["function"]].append((idx, model))

    converted = []
    skipped_without_hard_constraints = 0
    skipped_infeasible = 0

    for idx, (query, workflow) in enumerate(zip(requirements, workflows)):
        hard_constraints = make_hard_constraints(workflow["cons"])
        if not hard_constraints:
            skipped_without_hard_constraints += 1
            continue

        tasks = flatten_workflow(workflow["flow"])
        best = best_by_req.get(idx, {})
        gold_ids = best.get("best_solution", [])

        candidate_sets = {}
        gold_steps = []
        for task_idx, task in enumerate(tasks):
            gold_resource_id = gold_ids[task_idx] if task_idx < len(gold_ids) else None
            candidate_sets[task["candidate_set_id"]] = {
                "candidate_type": "model_service",
                "required_function": task["required_function"],
                "candidates": build_candidates(
                    task["required_function"],
                    models_by_function,
                    gold_resource_id,
                    top_k,
                ),
            }
            if gold_resource_id is not None:
                service = models[gold_resource_id]
                gold_steps.append(
                    {
                        "step_id": task["step_id"],
                        "selected_resource_id": gold_resource_id,
                        "selected_resource_name": service["service_name"],
                        "function": service["function"],
                    }
                )

        item = {
            "id": f"hsc_{idx:06d}",
            "dataset": "HSC",
            "split": "all_hard_constraints_feasible" if filter_infeasible else "all_hard_constraints",
            "domain": "service_composition",
            "query": query,
            "hard_constraints": hard_constraints,
            "commonsense_constraints": [],
            "candidate_sets": candidate_sets,
            "task_structure": {
                "source": "gold_workflow",
                "steps_are_given": True,
                "expected_step_type": "service_selection",
                "workflow": workflow["flow"],
                "steps": tasks,
            },
            "output_schema": {
                "type": "object",
                "required": ["steps"],
                "step_type": "service_selection",
                "step_required_fields": [
                    "step_id",
                    "selected_resource_id",
                    "selected_resource_name",
                    "function",
                ],
            },
            "gold_steps": gold_steps,
        }
        if filter_infeasible and checker.check_partial(Requirement.from_dict(item), []).get("status") != "sat":
            skipped_infeasible += 1
            continue
        converted.append(item)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    return {
        "output": str(output),
        "total_source": len(requirements),
        "converted": len(converted),
        "skipped_without_hard_constraints": skipped_without_hard_constraints,
        "skipped_infeasible": skipped_infeasible,
        "top_k_per_step": top_k,
        "filter_infeasible": filter_infeasible,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    dataset_dir = Path(__file__).resolve().parents[1]
    parser.add_argument("--base-dir", type=Path, default=dataset_dir / "source")
    parser.add_argument("--output", type=Path, default=dataset_dir / "requirements.json")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--filter-infeasible", action="store_true", help="Filter requirements whose candidate sets cannot satisfy hard constraints. This is slow for the full HSC set.")
    args = parser.parse_args()

    summary = convert(args.base_dir, args.output, args.top_k, filter_infeasible=args.filter_infeasible)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
