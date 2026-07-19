#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

def main() -> None:
    parser = argparse.ArgumentParser(description="Sample feasible HSC requirements from requirements.full.json.")
    dataset_dir = Path(__file__).resolve().parents[1]
    parser.add_argument("--input", type=Path, default=dataset_dir / "requirements.full.json")
    parser.add_argument("--output", type=Path, default=dataset_dir / "requirements.json")
    parser.add_argument("--sample-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-checked", type=int, default=0, help="Stop after checking this many shuffled items; 0 means no limit.")
    parser.add_argument(
        "--check",
        choices=["gold", "bounds"],
        default="gold",
        help="gold keeps items whose gold_steps satisfy hard constraints; bounds uses fast independent per-constraint bounds.",
    )
    args = parser.parse_args()

    raw = _load_json(args.input)
    rng = random.Random(args.seed)
    indices = list(range(len(raw)))
    rng.shuffle(indices)

    selected: list[dict[str, Any]] = []
    infeasible = 0
    checked = 0

    for idx in indices:
        if args.max_checked and checked >= args.max_checked:
            break
        checked += 1
        item = raw[idx]
        if _is_feasible(item, args.check):
            selected.append(item)
            if len(selected) >= args.sample_size:
                break
        else:
            infeasible += 1

    if len(selected) < args.sample_size:
        raise SystemExit(f"Only found {len(selected)} feasible requirements after checking {checked} items.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "sample_size": len(selected),
                "seed": args.seed,
                "checked": checked,
                "skipped_infeasible": infeasible,
                "first_ids": [item["id"] for item in selected[:10]],
                "last_ids": [item["id"] for item in selected[-10:]],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list.")
    return data


def _is_feasible(item: dict[str, Any], mode: str) -> bool:
    if mode == "gold":
        return _gold_steps_satisfy(item)
    return _bounds_allow_satisfaction(item)


def _gold_steps_satisfy(item: dict[str, Any]) -> bool:
    gold_steps = item.get("gold_steps") or []
    specs = item.get("task_structure", {}).get("steps") or []
    if len(gold_steps) != len(specs):
        return False
    totals: dict[str, float] = {}
    for spec, step in zip(specs, gold_steps):
        if step.get("step_id") != spec.get("step_id"):
            return False
        candidate = _candidate_by_id(item, spec["candidate_set_id"], step.get("selected_resource_id"))
        if candidate is None:
            return False
        for field, value in candidate.get("attributes", {}).items():
            if isinstance(value, (int, float)):
                totals[field] = totals.get(field, 0.0) + float(value)
    return _constraints_satisfied(item, totals, len(specs))


def _bounds_allow_satisfaction(item: dict[str, Any]) -> bool:
    specs = item.get("task_structure", {}).get("steps") or []
    n = len(specs)
    for constraint in item.get("hard_constraints") or []:
        field = constraint.get("field")
        if not field:
            continue
        per_step = []
        for spec in specs:
            candidates = item["candidate_sets"][spec["candidate_set_id"]]["candidates"]
            values = [float(candidate.get("attributes", {}).get(field, 0.0)) for candidate in candidates]
            if not values:
                return False
            per_step.append(values)
        op = constraint.get("operator")
        threshold = float(constraint.get("value"))
        best = sum(max(values) if op in {">", ">="} else min(values) for values in per_step) / n
        if not _compare(best, op, threshold):
            return False
    return True


def _constraints_satisfied(item: dict[str, Any], totals: dict[str, float], n: int) -> bool:
    for constraint in item.get("hard_constraints") or []:
        field = constraint.get("field")
        if not field:
            continue
        avg = totals.get(field, 0.0) / n
        if not _compare(avg, constraint.get("operator"), float(constraint.get("value"))):
            return False
    return True


def _compare(value: float, operator: str, threshold: float) -> bool:
    if operator == ">":
        return value > threshold
    if operator == ">=":
        return value >= threshold
    if operator == "<":
        return value < threshold
    if operator == "<=":
        return value <= threshold
    if operator in {"=", "=="}:
        return value == threshold
    return False


def _candidate_by_id(item: dict[str, Any], candidate_set_id: str, resource_id: Any) -> dict[str, Any] | None:
    for candidate in item["candidate_sets"][candidate_set_id]["candidates"]:
        if candidate.get("resource_id") == resource_id:
            return candidate
    return None


if __name__ == "__main__":
    main()
