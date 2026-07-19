#!/usr/bin/env python3
"""Build dense embeddings for the HSC service catalog."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


QOS_FIELDS = (
    "normalized_downloads",
    "normalized_likes",
    "normalized_response_times",
    "normalized_waiting_times",
    "reliabilities",
    "successabilities",
)


def main() -> None:
    dataset_dir = Path(__file__).resolve().parents[1]
    project_dir = dataset_dir.parents[1]
    parser = argparse.ArgumentParser(description="Build an embedding index for HSC services.")
    parser.add_argument("--catalog", type=Path, default=dataset_dir / "service_catalog.json")
    parser.add_argument("--task-descriptions", type=Path, default=dataset_dir / "task_description.json")
    parser.add_argument("--model", type=Path, default=project_dir / "models" / "bge-small-en-v1.5")
    parser.add_argument("--output-dir", type=Path, default=dataset_dir / "embeddings")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    catalog = _load_json(args.catalog)
    descriptions = _load_json(args.task_descriptions) if args.task_descriptions.exists() else {}
    services = _flatten_services(catalog)
    texts = [_service_text(service, descriptions) for service in services]

    model = SentenceTransformer(str(args.model))
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = args.output_dir / "hsc_service_embeddings.npy"
    metadata_path = args.output_dir / "hsc_service_metadata.json"
    manifest_path = args.output_dir / "manifest.json"

    np.save(embedding_path, np.asarray(embeddings, dtype=np.float32))
    metadata = [
        {
            "resource_id": service.get("resource_id"),
            "name": service.get("name"),
            "function": service.get("function"),
            "coarse_function": service.get("coarse_function") or _coarse_function(service.get("function")),
            "quality_score": service.get("quality_score"),
            "attributes": service.get("attributes", {}),
            "embedding_text": text,
        }
        for service, text in zip(services, texts)
    ]
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "catalog": str(args.catalog),
        "model": str(args.model),
        "embedding_file": str(embedding_path),
        "metadata_file": str(metadata_path),
        "num_services": len(services),
        "embedding_dim": int(np.asarray(embeddings).shape[1]) if len(services) else 0,
        "normalized": True,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _flatten_services(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    services_by_function = catalog.get("services_by_function", catalog)
    services = []
    for items in services_by_function.values():
        services.extend(items)
    return sorted(services, key=lambda item: int(item.get("resource_id", 0)))


def _service_text(service: dict[str, Any], descriptions: dict[str, str]) -> str:
    function = str(service.get("function") or "")
    coarse = str(service.get("coarse_function") or _coarse_function(function))
    attrs = service.get("attributes", {})
    qos_text = " ".join(f"{field} {attrs.get(field)}" for field in QOS_FIELDS if field in attrs)
    return " ".join(
        part
        for part in (
            f"service name: {service.get('name')}",
            f"coarse function: {coarse.replace('-', ' ')}",
            f"fine function: {function.replace('-', ' ').replace('/', ' ')}",
            f"description: {descriptions.get(coarse, '')}",
            f"qos: {qos_text}",
        )
        if part
    )


def _coarse_function(value: Any) -> str:
    return str(value or "").split("/", 1)[0]


if __name__ == "__main__":
    main()
