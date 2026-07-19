from __future__ import annotations

import math
from typing import Any

from asc.schemas import Requirement


def candidate_payload(
    requirement: Requirement,
    *,
    limit_per_set: int = 20,
    retrieved: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    if requirement.dataset.lower() == "hsc":
        return {
            spec["step_id"]: _compact_set(
                requirement.candidate_sets.get(spec.get("candidate_set_id") or spec["step_id"], {}),
                limit=limit_per_set,
                override_candidates=None if retrieved is None else retrieved.get(spec["step_id"]),
            )
            for spec in requirement.steps
        }
    return {
        spec["step_id"]: _travel_candidates_for_step(
            requirement,
            spec,
            limit_per_set=limit_per_set,
            retrieved=retrieved,
        )
        for spec in requirement.steps
    }


def all_candidate_records(requirement: Requirement, step_spec: dict[str, Any]) -> list[dict[str, Any]]:
    if requirement.dataset.lower() == "hsc":
        set_id = step_spec.get("candidate_set_id") or step_spec.get("step_id")
        return [
            {"candidate_set_id": set_id, "candidate_type": "model_service", "candidate": item}
            for item in requirement.candidate_sets.get(set_id, {}).get("candidates", [])
        ]
    records = []
    date = step_spec.get("date")
    destination = _constraint_value(requirement, "destination")
    for key, candidate_set in requirement.candidate_sets.items():
        ctype = candidate_set.get("candidate_type")
        if ctype == "transportation" and date and date not in key and not key.endswith(":ground"):
            continue
        if ctype in {"restaurant", "attraction", "accommodation"} and destination and not key.endswith(f":{destination}"):
            continue
        for candidate in candidate_set.get("candidates", []):
            records.append({"candidate_set_id": key, "candidate_type": ctype, "candidate": candidate})
    return records


def compact_record(record: dict[str, Any]) -> dict[str, Any]:
    candidate = record["candidate"]
    out = {
        "candidate_set_id": record.get("candidate_set_id"),
        "candidate_type": record.get("candidate_type"),
        "resource_id": candidate.get("resource_id"),
        "name": candidate.get("name"),
        "function": candidate.get("function"),
        "mode": candidate.get("mode"),
        "estimated_cost": _candidate_cost(record.get("candidate_type"), candidate),
        "attributes": candidate.get("attributes", {}),
    }
    return {key: value for key, value in out.items() if value not in (None, {}, [])}


def _travel_candidates_for_step(
    requirement: Requirement,
    step_spec: dict[str, Any],
    *,
    limit_per_set: int,
    retrieved: dict[str, list[dict[str, Any]]] | None,
) -> dict[str, Any]:
    if retrieved is not None and step_spec["step_id"] in retrieved:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for record in retrieved[step_spec["step_id"]]:
            grouped.setdefault(str(record.get("candidate_type") or "unknown"), []).append(compact_record(record))
        return grouped
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in all_candidate_records(requirement, step_spec):
        grouped.setdefault(str(record.get("candidate_type") or "unknown"), []).append(compact_record(record))
    return {key: values[:limit_per_set] for key, values in grouped.items()}


def _compact_set(
    candidate_set: dict[str, Any],
    *,
    limit: int,
    override_candidates: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    candidates = override_candidates
    if candidates is None:
        candidates = [
            {"candidate_set_id": None, "candidate_type": candidate_set.get("candidate_type"), "candidate": item}
            for item in candidate_set.get("candidates", [])
        ]
    compact = [compact_record(item) for item in candidates[:limit]]
    return {
        "candidate_type": candidate_set.get("candidate_type"),
        "required_function": candidate_set.get("required_function"),
        "candidate_count": len(candidate_set.get("candidates", [])),
        "shown_candidates": compact,
    }


def _candidate_cost(candidate_type: str | None, candidate: dict[str, Any], people: int = 1) -> float | None:
    attrs = candidate.get("attributes", {})
    if attrs.get("available") is False:
        return None
    if candidate_type == "transportation":
        return float(attrs.get("Price") or attrs.get("cost") or 0) * people
    if candidate_type == "restaurant":
        return float(attrs.get("Average Cost") or 0) * people
    if candidate_type == "accommodation":
        occupancy = float(attrs.get("maximum occupancy") or people or 1)
        rooms = math.ceil(people / occupancy) if occupancy else 1
        return float(attrs.get("price") or 0) * rooms
    return None


def _constraint_value(requirement: Requirement, ctype: str) -> Any:
    for constraint in list(requirement.hard_constraints) + list(requirement.commonsense_constraints):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    return None
