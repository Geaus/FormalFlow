from __future__ import annotations

import re
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from asc.schemas import Requirement


def normalize_step(requirement: Requirement, step_spec: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(step, dict):
        return step
    if requirement.dataset.lower() == "hsc":
        return _normalize_hsc_step(requirement, step_spec, step)
    if requirement.dataset.lower() == "travelplanner":
        return _normalize_travel_step(requirement, step_spec, step)
    return step


def _normalize_hsc_step(requirement: Requirement, step_spec: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    out = dict(step)
    set_id = step_spec.get("candidate_set_id") or step_spec.get("step_id")
    candidates = requirement.candidate_sets.get(set_id, {}).get("candidates", [])
    candidate = _candidate_by_id(candidates, out.get("selected_resource_id"))
    if candidate is None:
        candidate = _candidate_by_name(candidates, out.get("selected_resource_name") or out.get("name"))
    if candidate is not None:
        out["selected_resource_id"] = candidate.get("resource_id")
        out["selected_resource_name"] = candidate.get("name")
        out["function"] = candidate.get("function") or step_spec.get("required_function")
    else:
        catalog_candidate = _hsc_catalog_candidate(out.get("selected_resource_id"))
        if catalog_candidate is not None:
            out["selected_resource_id"] = catalog_candidate.get("resource_id")
            out["selected_resource_name"] = catalog_candidate.get("name")
            out["function"] = catalog_candidate.get("function") or out.get("function") or step_spec.get("required_function")
    if out.get("step_id") != step_spec.get("step_id"):
        out["_original_step_id"] = out.get("step_id")
        out["step_id"] = step_spec.get("step_id")
    if out.get("function") is None and step_spec.get("required_function"):
        out["function"] = step_spec.get("required_function")
    return out


def _normalize_travel_step(requirement: Requirement, step_spec: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    out = dict(step)
    if out.get("step_id") != step_spec.get("step_id"):
        out["_original_step_id"] = out.get("step_id")
        out["step_id"] = step_spec.get("step_id")
    activity_city = _destination(requirement)
    if activity_city:
        if out.get("current_city") != activity_city:
            out["_original_current_city"] = out.get("current_city")
        out["current_city"] = activity_city

    indexes = _travel_indexes(requirement, step_spec)
    for field, ctype in (
        ("transportation", "transportation"),
        ("breakfast", "restaurant"),
        ("lunch", "restaurant"),
        ("dinner", "restaurant"),
        ("accommodation", "accommodation"),
    ):
        out[field] = _normalize_ref(out.get(field), indexes.get(ctype, []))
    attractions = out.get("attractions") or []
    if isinstance(attractions, (str, dict)):
        attractions = [attractions]
    out["attractions"] = [
        _normalize_ref(item, indexes.get("attraction", []))
        for item in attractions
        if item not in (None, "-", "")
    ]
    return out


def _travel_indexes(requirement: Requirement, step_spec: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    date = step_spec.get("date")
    out: dict[str, list[dict[str, Any]]] = {"transportation": [], "restaurant": [], "attraction": [], "accommodation": []}
    for key, candidate_set in requirement.candidate_sets.items():
        ctype = candidate_set.get("candidate_type")
        if ctype == "transportation" and date and date not in key and not key.endswith(":ground"):
            continue
        if ctype in out:
            out[ctype].extend(candidate_set.get("candidates", []))
    return out


def _normalize_ref(ref: Any, candidates: list[dict[str, Any]]) -> Any:
    if ref in (None, "-", ""):
        return None
    if isinstance(ref, dict):
        candidate = _candidate_by_id(candidates, ref.get("resource_id"))
        if candidate is None:
            candidate = _candidate_by_name(candidates, ref.get("name") or ref.get("resource_name"))
    else:
        candidate = _candidate_by_name(candidates, str(ref))
    if candidate is None:
        return ref
    return {"resource_id": candidate.get("resource_id"), "name": candidate.get("name")}


def _candidate_by_id(candidates: list[dict[str, Any]], resource_id: Any) -> dict[str, Any] | None:
    if resource_id in (None, ""):
        return None
    for candidate in candidates:
        if str(candidate.get("resource_id")) == str(resource_id):
            return candidate
    return None


def _candidate_by_name(candidates: list[dict[str, Any]], name: Any) -> dict[str, Any] | None:
    if not name:
        return None
    needle = _norm_name(str(name))
    exact = [candidate for candidate in candidates if _norm_name(str(candidate.get("name", ""))) == needle]
    if len(exact) == 1:
        return exact[0]
    contained = [
        candidate
        for candidate in candidates
        if needle and (needle in _norm_name(str(candidate.get("name", ""))) or _norm_name(str(candidate.get("name", ""))) in needle)
    ]
    if len(contained) == 1:
        return contained[0]
    return None


def _norm_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


@lru_cache(maxsize=1)
def _hsc_catalog_index() -> dict[str, dict[str, Any]]:
    path = Path("dataset/HSC/service_catalog.json")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    index = {}
    for items in (raw.get("services_by_function", {}) if isinstance(raw, dict) else {}).values():
        if not isinstance(items, list):
            continue
        for item in items:
            index[str(item.get("resource_id"))] = item
    return index


def _hsc_catalog_candidate(resource_id: Any) -> dict[str, Any] | None:
    return _hsc_catalog_index().get(str(resource_id))


def _destination(requirement: Requirement) -> str | None:
    for constraint in list(requirement.hard_constraints) + list(getattr(requirement, "commonsense_constraints", [])):
        if constraint.get("type") == "destination":
            return constraint.get("value")
    return None
