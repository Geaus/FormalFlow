from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import numpy as np

from asc.baselines.candidates import all_candidate_records
from asc.schemas import Requirement


class CandidateRetriever:
    def __init__(self, model_path: str | Path = "models/bge-small-en-v1.5"):
        self.model_path = Path(model_path)
        self.model = _load_model(self.model_path)
        self.hsc_embeddings, self.hsc_metadata = _load_hsc_embedding_index()

    def retrieve(self, requirement: Requirement, *, top_k: int = 10) -> dict[str, list[dict[str, Any]]]:
        if self.model is None:
            return {
                spec["step_id"]: all_candidate_records(requirement, spec)[:top_k]
                for spec in requirement.steps
            }
        out = {}
        for spec in requirement.steps:
            records = all_candidate_records(requirement, spec)
            if not records:
                out[spec["step_id"]] = []
                continue
            query = _retrieval_query(requirement, spec)
            texts = [_record_text(record) for record in records]
            query_vec = np.asarray(self.model.encode([query], normalize_embeddings=True)[0], dtype=np.float32)
            matrix = np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=64), dtype=np.float32)
            query_vec = np.nan_to_num(query_vec, nan=0.0, posinf=0.0, neginf=0.0)
            matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                scores = matrix @ query_vec
            scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
            order = np.argsort(scores)[::-1][:top_k]
            out[spec["step_id"]] = [records[int(index)] for index in order]
        return out

    def retrieve_hsc_global(self, query: str, *, top_k: int = 20) -> list[dict[str, Any]]:
        """Retrieve HSC services from the global catalog, not benchmark candidate_sets."""
        records = _hsc_global_records()
        if not records:
            return []
        if self.model is None or self.hsc_embeddings is None or not self.hsc_metadata:
            return _fallback_hsc_records(query, top_k)
        query_vec = np.asarray(self.model.encode([query], normalize_embeddings=True)[0], dtype=np.float32)
        query_vec = np.nan_to_num(query_vec, nan=0.0, posinf=0.0, neginf=0.0)
        matrix = np.nan_to_num(self.hsc_embeddings, nan=0.0, posinf=0.0, neginf=0.0)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = matrix @ query_vec
        scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
        order = np.argsort(scores)[::-1][:top_k]
        metadata_by_id = {str(item.get("resource_id")): item for item in self.hsc_metadata}
        out = []
        for index in order:
            meta = metadata_by_id.get(str(self.hsc_metadata[int(index)].get("resource_id")))
            if meta is not None:
                out.append(_hsc_record(meta))
        return out

    def retrieve_hsc_for_plan(
        self,
        requirement: Requirement,
        workflow_plan: list[dict[str, Any]],
        *,
        top_k: int = 20,
    ) -> dict[str, list[dict[str, Any]]]:
        out = {}
        fallback_steps = requirement.steps[: len(workflow_plan)] if workflow_plan else requirement.steps
        for index, spec in enumerate(fallback_steps):
            planned = workflow_plan[index] if index < len(workflow_plan) and isinstance(workflow_plan[index], dict) else {}
            intent = planned.get("function") or planned.get("intended_function") or planned.get("intent") or planned.get("capability")
            query = " ".join(str(part) for part in (requirement.query, intent) if part)
            out[str(spec.get("step_id"))] = self.retrieve_hsc_global(query, top_k=top_k)
        return out


def _retrieval_query(requirement: Requirement, spec: dict[str, Any]) -> str:
    return " ".join(
        str(part)
        for part in (
            requirement.query,
            spec.get("required_function"),
            spec.get("date"),
            spec.get("step_id"),
        )
        if part
    )


def _record_text(record: dict[str, Any]) -> str:
    candidate = record["candidate"]
    attrs = candidate.get("attributes", {})
    return " ".join(
        str(part)
        for part in (
            record.get("candidate_type"),
            candidate.get("name"),
            candidate.get("function"),
            candidate.get("mode"),
            attrs.get("Cuisines"),
            attrs.get("room type"),
            attrs.get("house_rules"),
            attrs,
        )
        if part
    )


@lru_cache(maxsize=1)
def _load_hsc_embedding_index() -> tuple[np.ndarray | None, list[dict[str, Any]]]:
    embedding_path = Path("dataset/HSC/embeddings/hsc_service_embeddings.npy")
    metadata_path = Path("dataset/HSC/embeddings/hsc_service_metadata.json")
    if not embedding_path.exists() or not metadata_path.exists():
        return None, []
    with metadata_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    if not isinstance(metadata, list):
        return None, []
    try:
        embeddings = np.asarray(np.load(embedding_path), dtype=np.float32)
    except Exception:
        return None, metadata
    if len(embeddings) != len(metadata):
        return None, metadata
    return embeddings, metadata


@lru_cache(maxsize=1)
def _hsc_global_records() -> list[dict[str, Any]]:
    metadata = _load_hsc_embedding_index()[1]
    if metadata:
        return [_hsc_record(item) for item in metadata]
    path = Path("dataset/HSC/service_catalog.json")
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    records = []
    for items in (raw.get("services_by_function", {}) if isinstance(raw, dict) else {}).values():
        if isinstance(items, list):
            records.extend(_hsc_record(item) for item in items)
    return records


def _hsc_record(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_set_id": "hsc_global_catalog",
        "candidate_type": "model_service",
        "candidate": candidate,
    }


def _fallback_hsc_records(query: str, top_k: int) -> list[dict[str, Any]]:
    terms = {part for part in query.lower().replace("/", " ").replace("-", " ").split() if len(part) > 2}
    scored = []
    for record in _hsc_global_records():
        text = _record_text(record).lower().replace("/", " ").replace("-", " ")
        lexical = sum(1 for term in terms if term in text)
        quality = float(record["candidate"].get("quality_score") or 0.0)
        scored.append((lexical, quality, record))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:top_k]]


@lru_cache(maxsize=2)
def _load_model(model_path: Path) -> Any:
    if not model_path.exists():
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError:
        return None
    return SentenceTransformer(str(model_path))
