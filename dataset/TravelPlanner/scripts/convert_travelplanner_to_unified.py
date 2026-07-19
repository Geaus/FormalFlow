#!/usr/bin/env python3
"""Convert TravelPlanner train/validation into the unified planning format."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


def parse_literal(value: Any) -> Any:
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


def normalize_key(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", text.strip())
    return text.strip("_").lower()


def make_resource_id(prefix: str, name: str, idx: int) -> str:
    return f"{prefix}_{idx}_{normalize_key(name)[:60]}"


def parse_transport_text(text: str) -> dict[str, Any]:
    duration = None
    distance = None
    cost = None
    duration_match = re.search(r"duration:\s*([^,]+)", text)
    distance_match = re.search(r"distance:\s*([^,]+)", text)
    cost_match = re.search(r"cost:\s*([0-9]+)", text)
    if duration_match:
        duration = duration_match.group(1).strip()
    if distance_match:
        distance = distance_match.group(1).strip()
    if cost_match:
        cost = int(cost_match.group(1))
    return {"duration": duration, "distance": distance, "cost": cost, "raw": text}


def parse_transport_key(key: str) -> dict[str, Any]:
    flight = re.match(r"Flight from (.+) to (.+) on (\d{4}-\d{2}-\d{2})", key)
    if flight:
        return {
            "mode": "flight",
            "origin": flight.group(1),
            "destination": flight.group(2),
            "date": flight.group(3),
        }
    ground = re.match(r"(Self-driving|Taxi) from (.+) to (.+)", key)
    if ground:
        return {
            "mode": ground.group(1).lower(),
            "origin": ground.group(2),
            "destination": ground.group(3),
            "date": None,
        }
    return {"mode": "transportation", "origin": None, "destination": None, "date": None}


def convert_ref_info(ref_info: dict[str, Any]) -> dict[str, Any]:
    candidate_sets: dict[str, Any] = {}
    for key, value in ref_info.items():
        if key.startswith("Attractions in "):
            city = key.removeprefix("Attractions in ")
            candidates = []
            for idx, item in enumerate(value):
                candidates.append(
                    {
                        "resource_id": make_resource_id("attraction", item["Name"], idx),
                        "name": item["Name"],
                        "attributes": item,
                    }
                )
            candidate_sets[f"attractions:{city}"] = {
                "candidate_type": "attraction",
                "city": city,
                "candidates": candidates,
            }
        elif key.startswith("Restaurants in "):
            city = key.removeprefix("Restaurants in ")
            candidates = []
            for idx, item in enumerate(value):
                candidates.append(
                    {
                        "resource_id": make_resource_id("restaurant", item["Name"], idx),
                        "name": item["Name"],
                        "attributes": item,
                    }
                )
            candidate_sets[f"restaurants:{city}"] = {
                "candidate_type": "restaurant",
                "city": city,
                "candidates": candidates,
            }
        elif key.startswith("Accommodations in "):
            city = key.removeprefix("Accommodations in ")
            candidates = []
            for idx, item in enumerate(value):
                candidates.append(
                    {
                        "resource_id": make_resource_id("accommodation", item["NAME"], idx),
                        "name": item["NAME"],
                        "attributes": item,
                    }
                )
            candidate_sets[f"accommodations:{city}"] = {
                "candidate_type": "accommodation",
                "city": city,
                "candidates": candidates,
            }
        elif key.startswith("Flight from "):
            meta = parse_transport_key(key)
            set_id = f"transportation:{meta['origin']}->{meta['destination']}:{meta['date']}"
            candidates = []
            if isinstance(value, list):
                for idx, item in enumerate(value):
                    flight_number = item["Flight Number"]
                    candidates.append(
                        {
                            "resource_id": f"flight_{flight_number}",
                            "name": f"Flight Number: {flight_number}",
                            "mode": "flight",
                            "attributes": item,
                        }
                    )
            else:
                candidates.append(
                    {
                        "resource_id": make_resource_id("flight_unavailable", key, 0),
                        "name": key,
                        "mode": "flight",
                        "attributes": {"available": False, "raw": value},
                    }
                )
            candidate_sets[set_id] = {
                "candidate_type": "transportation",
                "origin": meta["origin"],
                "destination": meta["destination"],
                "date": meta["date"],
                "candidates": candidates,
            }
        elif key.startswith("Self-driving from ") or key.startswith("Taxi from "):
            meta = parse_transport_key(key)
            set_id = f"transportation:{meta['origin']}->{meta['destination']}:ground"
            candidate_sets.setdefault(
                set_id,
                {
                    "candidate_type": "transportation",
                    "origin": meta["origin"],
                    "destination": meta["destination"],
                    "date": None,
                    "candidates": [],
                },
            )
            candidate_sets[set_id]["candidates"].append(
                {
                    "resource_id": make_resource_id(meta["mode"], key, len(candidate_sets[set_id]["candidates"])),
                    "name": key,
                    "mode": meta["mode"],
                    "attributes": parse_transport_text(value),
                }
            )
    return candidate_sets


def make_hard_constraints(row: pd.Series) -> list[dict[str, Any]]:
    constraints = [
        {"type": "budget", "operator": "<=", "value": int(row["budget"]), "unit": "USD"},
    ]
    local_constraints = parse_literal(row["local_constraint"])
    for key, value in local_constraints.items():
        if value is not None:
            constraints.append({"type": key.replace(" ", "_"), "operator": "satisfy", "value": value})
    return constraints


def make_commonsense_constraints(row: pd.Series) -> list[dict[str, Any]]:
    """Structured non-local trip fields from the original TravelPlanner query."""
    return [
        {"type": "people_number", "operator": "=", "value": int(row["people_number"])},
        {"type": "days", "operator": "=", "value": int(row["days"])},
        {"type": "origin", "operator": "=", "value": row["org"]},
        {"type": "destination", "operator": "=", "value": row["dest"]},
        {"type": "date_range", "operator": "=", "value": parse_literal(row["date"])},
        {
            "type": "visiting_city_number",
            "operator": "=",
            "value": int(row["visiting_city_number"]),
        },
    ]


def make_task_structure(row: pd.Series) -> dict[str, Any]:
    days = int(row["days"])
    dates = parse_literal(row["date"])
    return {
        "source": "gold_trip_spec",
        "steps_are_given": True,
        "expected_step_type": "daily_itinerary",
        "num_steps": days,
        "dates": dates,
        "steps": [
            {
                "step_id": f"day_{day}",
                "step_type": "daily_itinerary",
                "date": dates[day - 1] if day - 1 < len(dates) else None,
                "required_fields": [
                    "current_city",
                    "transportation",
                    "breakfast",
                    "lunch",
                    "dinner",
                    "attractions",
                    "accommodation",
                ],
            }
            for day in range(1, days + 1)
        ],
    }


def parse_gold_steps(row: pd.Series) -> Any:
    if "annotated_plan" not in row or pd.isna(row["annotated_plan"]):
        return None
    try:
        return parse_literal(row["annotated_plan"])
    except Exception:
        return None


def read_ref_infos(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def convert_split(data_dir: Path, split: str) -> list[dict[str, Any]]:
    csv_path = data_dir / f"{split}.csv"
    ref_path = data_dir / f"{split}_ref_info.jsonl"
    df = pd.read_csv(csv_path)
    ref_infos = read_ref_infos(ref_path)
    if len(df) != len(ref_infos):
        raise ValueError(f"{split}: CSV rows ({len(df)}) and ref rows ({len(ref_infos)}) differ")

    converted = []
    for idx, row in df.iterrows():
        if not {"budget", "people_number", "local_constraint", "visiting_city_number"}.issubset(df.columns):
            continue
        converted.append(
            {
                "id": f"travelplanner_{split}_{idx:06d}",
                "dataset": "TravelPlanner",
                "split": split,
                "domain": "travel_planning",
                "query": row["query"],
                "hard_constraints": make_hard_constraints(row),
                "commonsense_constraints": make_commonsense_constraints(row),
                "candidate_sets": convert_ref_info(ref_infos[idx]),
                "task_structure": make_task_structure(row),
                "output_schema": {
                    "type": "object",
                    "required": ["steps"],
                    "step_type": "daily_itinerary",
                    "step_required_fields": [
                        "step_id",
                        "current_city",
                        "transportation",
                        "breakfast",
                        "lunch",
                        "dinner",
                        "attractions",
                        "accommodation",
                    ],
                },
                "gold_steps": parse_gold_steps(row),
            }
        )
    return converted


def convert(data_dir: Path, output: Path, splits: list[str]) -> dict[str, Any]:
    converted = []
    split_counts = {}
    for split in splits:
        items = convert_split(data_dir, split)
        split_counts[split] = len(items)
        converted.extend(items)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    return {"output": str(output), "converted": len(converted), "split_counts": split_counts}


def main() -> None:
    parser = argparse.ArgumentParser()
    dataset_dir = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=dataset_dir / "source",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=dataset_dir / "requirements.json",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "validation"])
    args = parser.parse_args()

    summary = convert(args.data_dir, args.output, args.splits)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
