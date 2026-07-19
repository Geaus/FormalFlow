#!/usr/bin/env python3
"""Build a global HSC service catalog grouped by coarse function."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def service_quality(service: dict[str, Any]) -> float:
    return (
        float(service.get("normalized_downloads", 0.0))
        + float(service.get("normalized_likes", 0.0))
        + float(service.get("reliabilities", 0.0))
        + float(service.get("successabilities", 0.0))
        + (1.0 - float(service.get("normalized_response_times", 1.0)))
        + (1.0 - float(service.get("normalized_waiting_times", 1.0)))
    )


def compact_service(resource_id: int, service: dict[str, Any]) -> dict[str, Any]:
    return {
        "resource_id": resource_id,
        "name": service["service_name"],
        "function": service["function"],
        "coarse_function": str(service["function"]).split("/", 1)[0],
        "quality_score": service_quality(service),
        "attributes": {
            "normalized_downloads": service["normalized_downloads"],
            "normalized_likes": service["normalized_likes"],
            "normalized_response_times": service["normalized_response_times"],
            "normalized_waiting_times": service["normalized_waiting_times"],
            "reliabilities": service["reliabilities"],
            "successabilities": service["successabilities"],
        },
    }


def build_catalog(source: Path) -> dict[str, Any]:
    with source.open("r", encoding="utf-8") as fh:
        models = json.load(fh)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, model in enumerate(models):
        item = compact_service(idx, model)
        grouped[item["coarse_function"]].append(item)

    services_by_function = {
        function: sorted(items, key=lambda item: (-float(item["quality_score"]), int(item["resource_id"])))
        for function, items in sorted(grouped.items())
    }
    return {
        "source": str(source),
        "total_services": len(models),
        "coarse_function_count": len(services_by_function),
        "counts": {function: len(items) for function, items in services_by_function.items()},
        "services_by_function": services_by_function,
    }


def main() -> None:
    dataset_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=dataset_dir / "source" / "normalized_model.json")
    parser.add_argument("--output", type=Path, default=dataset_dir / "service_catalog.json")
    args = parser.parse_args()

    catalog = build_catalog(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(catalog, fh, ensure_ascii=False, indent=2)
    summary = {
        "output": str(args.output),
        "total_services": catalog["total_services"],
        "coarse_function_count": catalog["coarse_function_count"],
        "max_candidates_per_function": max(catalog["counts"].values()) if catalog["counts"] else 0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
