from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from asc.schemas import Requirement


HSC_OBJECTIVE_FIELDS = {
    "average number of downloads": "normalized_downloads",
    "average number of likes": "normalized_likes",
    "average response time": "normalized_response_times",
    "average waiting time": "normalized_waiting_times",
    "reliability": "reliabilities",
    "successability": "successabilities",
}

HSC_MINIMIZE_FIELDS = {"normalized_response_times", "normalized_waiting_times"}
HSC_GLOBAL_TOP_POOL = 300
HSC_SEMANTIC_WEIGHT = 0.72
HSC_QOS_WEIGHT = 0.22
HSC_CONSTRAINT_WEIGHT = 0.06


def greedy_steps(requirement: Requirement) -> list[dict[str, Any]]:
    if requirement.dataset.lower() == "hsc":
        return _hsc_greedy_steps(requirement)
    if requirement.dataset.lower() == "travelplanner":
        return _travel_greedy_steps(requirement)
    return []


def _hsc_greedy_steps(requirement: Requirement) -> list[dict[str, Any]]:
    ranked = _hsc_rank_global_services(requirement)
    if ranked:
        return _hsc_global_greedy_steps(requirement, ranked)
    return _hsc_catalog_fallback_steps(requirement)


def _hsc_global_greedy_steps(requirement: Requirement, ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    steps = []
    used_resource_ids: set[str] = set()
    used_coarse_functions: set[str] = set()
    for index, spec in enumerate(requirement.steps):
        candidate = _hsc_choose_global_candidate(ranked, used_resource_ids, used_coarse_functions, index)
        if candidate is None:
            continue
        used_resource_ids.add(str(candidate.get("resource_id")))
        used_coarse_functions.add(_coarse_function(candidate.get("function")))
        steps.append(
            {
                "step_id": spec.get("step_id"),
                "selected_resource_id": candidate.get("resource_id"),
                "selected_resource_name": candidate.get("name"),
                "function": candidate.get("function"),
            }
        )
    return steps


def _hsc_choose_global_candidate(
    ranked: list[dict[str, Any]],
    used_resource_ids: set[str],
    used_coarse_functions: set[str],
    step_index: int,
) -> dict[str, Any] | None:
    best = None
    best_score = -float("inf")
    for item in ranked:
        candidate = item["candidate"]
        resource_id = str(candidate.get("resource_id"))
        if resource_id in used_resource_ids:
            continue
        coarse = _coarse_function(candidate.get("function"))
        diversity_bonus = 0.04 if coarse and coarse not in used_coarse_functions else -0.08
        rank_decay = 1.0 / (1.0 + 0.002 * item["rank"] * max(step_index, 1))
        score = item["score"] * rank_decay + diversity_bonus
        if score > best_score:
            best = candidate
            best_score = score
    return best


def _hsc_rank_global_services(requirement: Requirement) -> list[dict[str, Any]]:
    index = _hsc_embedding_index()
    if not index:
        return []
    query_vector = _hsc_query_vector(requirement, index["model_path"])
    if query_vector is None:
        return []
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        scores = index["embeddings"] @ query_vector
    scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
    pool_size = min(HSC_GLOBAL_TOP_POOL, len(scores))
    if pool_size == 0:
        return []
    order = np.argsort(scores)[::-1][:pool_size]
    ranked = []
    for rank, raw_index in enumerate(order):
        candidate = index["metadata"][int(raw_index)]
        semantic_score = float(scores[int(raw_index)])
        qos_score = _hsc_candidate_score(requirement, candidate)
        constraint_score = _hsc_constraint_score(requirement, candidate)
        score = (
            HSC_SEMANTIC_WEIGHT * semantic_score
            + HSC_QOS_WEIGHT * qos_score
            + HSC_CONSTRAINT_WEIGHT * constraint_score
        )
        ranked.append(
            {
                "rank": rank,
                "score": score,
                "semantic_score": semantic_score,
                "qos_score": qos_score,
                "constraint_score": constraint_score,
                "candidate": candidate,
            }
        )
    return ranked


def _hsc_candidate_score(requirement: Requirement, candidate: dict[str, Any]) -> float:
    attrs = candidate.get("attributes", {})
    score = 0.0
    used = False

    for metric, weight in _hsc_obj_func(requirement).items():
        weight = float(weight or 0.0)
        if weight == 0:
            continue
        field = HSC_OBJECTIVE_FIELDS.get(metric)
        if not field:
            continue
        value = float(attrs.get(field, 0.0) or 0.0)
        score += weight * (-value if field in HSC_MINIMIZE_FIELDS else value)
        used = True

    if used:
        return score
    return _neutral_hsc_quality(attrs)


def _hsc_constraint_score(requirement: Requirement, candidate: dict[str, Any]) -> float:
    attrs = candidate.get("attributes", {})
    if not requirement.hard_constraints:
        return 0.0
    scores = []
    for constraint in requirement.hard_constraints:
        field = constraint.get("field")
        if not field:
            continue
        value = float(attrs.get(field, 0.0) or 0.0)
        target = float(constraint.get("value", 0.0) or 0.0)
        op = constraint.get("operator")
        if op in {">", ">="}:
            scores.append(1.0 if value >= target else -(target - value))
        elif op in {"<", "<="}:
            scores.append(1.0 if value <= target else -(value - target))
    return sum(scores) / len(scores) if scores else 0.0


def _neutral_hsc_quality(attrs: dict[str, Any]) -> float:
    return (
        float(attrs.get("normalized_downloads", 0.0) or 0.0)
        + float(attrs.get("normalized_likes", 0.0) or 0.0)
        + float(attrs.get("reliabilities", 0.0) or 0.0)
        + float(attrs.get("successabilities", 0.0) or 0.0)
        - float(attrs.get("normalized_response_times", 0.0) or 0.0)
        - float(attrs.get("normalized_waiting_times", 0.0) or 0.0)
    )


def _hsc_catalog_fallback_steps(requirement: Requirement) -> list[dict[str, Any]]:
    catalog = _hsc_global_catalog()
    if not catalog:
        return []
    ranked = sorted(catalog, key=lambda item: _hsc_candidate_score(requirement, item), reverse=True)
    pool = [
        {"rank": idx, "score": _hsc_candidate_score(requirement, item), "candidate": item}
        for idx, item in enumerate(ranked[:HSC_GLOBAL_TOP_POOL])
    ]
    return _hsc_global_greedy_steps(requirement, pool)


def _travel_greedy_steps(requirement: Requirement) -> list[dict[str, Any]]:
    context = _TravelContext(requirement)
    steps = []
    for day_index, spec in enumerate(requirement.steps):
        current_city = context.destination or str(spec.get("current_city") or "")
        transportation = context.choose_transportation(spec)
        breakfast = None if day_index == 0 else context.choose_restaurant(required_cuisine=None)
        lunch = context.choose_restaurant(required_cuisine=context.next_required_cuisine())
        dinner = context.choose_restaurant(required_cuisine=context.next_required_cuisine())
        attractions = [context.choose_attraction(), context.choose_attraction()]
        accommodation = None
        if day_index < len(requirement.steps) - 1:
            accommodation = context.choose_accommodation()
        steps.append(
            {
                "step_id": spec.get("step_id"),
                "current_city": current_city,
                "transportation": _ref(transportation),
                "breakfast": _ref(breakfast),
                "lunch": _ref(lunch),
                "dinner": _ref(dinner),
                "attractions": [_ref(item) for item in attractions if item],
                "accommodation": _ref(accommodation),
            }
        )
    return steps


class _TravelContext:
    def __init__(self, requirement: Requirement):
        self.requirement = requirement
        self.people = int(_constraint_value(requirement, "people_number") or 1)
        self.destination = _constraint_value(requirement, "destination")
        self.transport_bans = {str(c.get("value")) for c in _all_constraints(requirement) if c.get("type") == "transportation"}
        self.room_type = _constraint_value(requirement, "room_type")
        self.house_rule = _constraint_value(requirement, "house_rule")
        self.required_cuisines = _required_cuisines(requirement)
        self.cuisine_index = 0
        self.used_restaurants: set[Any] = set()
        self.used_attractions: set[Any] = set()

    def choose_transportation(self, spec: dict[str, Any]) -> dict[str, Any] | None:
        date = spec.get("date")
        choices = []
        for key, candidate_set in self.requirement.candidate_sets.items():
            if candidate_set.get("candidate_type") != "transportation":
                continue
            if date and date not in key and not key.endswith(":ground"):
                continue
            for candidate in candidate_set.get("candidates", []):
                if self._transport_ok(candidate):
                    choices.append(candidate)
        return min(choices, key=lambda item: _travel_cost("transportation", item, self.people), default=None)

    def choose_restaurant(self, required_cuisine: str | None) -> dict[str, Any] | None:
        candidates = self._candidates("restaurant")
        preferred = [
            item
            for item in candidates
            if item.get("resource_id") not in self.used_restaurants
            and (required_cuisine is None or required_cuisine.lower() in str(item.get("attributes", {}).get("Cuisines", "")).lower())
        ]
        fallback = [item for item in candidates if item.get("resource_id") not in self.used_restaurants]
        pool = preferred or fallback or candidates
        choice = min(pool, key=lambda item: _travel_cost("restaurant", item, self.people), default=None)
        if choice:
            self.used_restaurants.add(choice.get("resource_id"))
        return choice

    def choose_attraction(self) -> dict[str, Any] | None:
        candidates = self._candidates("attraction")
        pool = [item for item in candidates if item.get("resource_id") not in self.used_attractions] or candidates
        choice = pool[0] if pool else None
        if choice:
            self.used_attractions.add(choice.get("resource_id"))
        return choice

    def choose_accommodation(self) -> dict[str, Any] | None:
        candidates = [
            item
            for item in self._candidates("accommodation")
            if _room_type_ok(item, self.room_type) and _house_rule_ok(item, self.house_rule)
        ] or self._candidates("accommodation")
        return min(candidates, key=lambda item: _travel_cost("accommodation", item, self.people), default=None)

    def next_required_cuisine(self) -> str | None:
        if not self.required_cuisines:
            return None
        cuisine = self.required_cuisines[self.cuisine_index % len(self.required_cuisines)]
        self.cuisine_index += 1
        return cuisine

    def _candidates(self, candidate_type: str) -> list[dict[str, Any]]:
        out = []
        for key, candidate_set in self.requirement.candidate_sets.items():
            if candidate_set.get("candidate_type") != candidate_type:
                continue
            if candidate_type in {"restaurant", "attraction", "accommodation"} and self.destination and not key.endswith(f":{self.destination}"):
                continue
            out.extend(candidate_set.get("candidates", []))
        return out

    def _transport_ok(self, candidate: dict[str, Any]) -> bool:
        if candidate.get("attributes", {}).get("available") is False:
            return False
        mode = candidate.get("mode", "")
        if "no flight" in self.transport_bans and mode == "flight":
            return False
        if "no self-driving" in self.transport_bans and mode == "self-driving":
            return False
        return True


def _required_cuisines(requirement: Requirement) -> list[str]:
    cuisines: list[str] = []
    for constraint in requirement.hard_constraints:
        if constraint.get("type") != "cuisine":
            continue
        value = constraint.get("value")
        if isinstance(value, list):
            cuisines.extend(str(item) for item in value if item)
        elif value:
            cuisines.append(str(value))
    return cuisines


def _travel_cost(candidate_type: str, candidate: dict[str, Any], people: int) -> float:
    attrs = candidate.get("attributes", {})
    if attrs.get("available") is False:
        return float("inf")
    if candidate_type == "transportation":
        return float(attrs.get("Price") or attrs.get("cost") or 0) * people
    if candidate_type == "restaurant":
        return float(attrs.get("Average Cost") or 0) * people
    if candidate_type == "accommodation":
        occupancy = float(attrs.get("maximum occupancy") or people or 1)
        rooms = math.ceil(people / occupancy) if occupancy else 1
        return float(attrs.get("price") or 0) * rooms
    return 0.0


def _ref(candidate: dict[str, Any] | None) -> dict[str, Any] | None:
    if not candidate:
        return None
    return {"resource_id": candidate.get("resource_id"), "name": candidate.get("name")}


def _room_type_ok(candidate: dict[str, Any], rule: str | None) -> bool:
    if not rule:
        return True
    room_type = candidate.get("attributes", {}).get("room type")
    expected = {"shared room": "Shared room", "private room": "Private room", "entire room": "Entire home/apt"}
    if rule == "not shared room":
        return room_type != "Shared room"
    return room_type == expected.get(rule, room_type)


def _house_rule_ok(candidate: dict[str, Any], rule: str | None) -> bool:
    if not rule:
        return True
    forbidden = {
        "smoking": "No smoking",
        "parties": "No parties",
        "children under 10": "No children under 10",
        "visitors": "No visitors",
        "pets": "No pets",
    }.get(rule)
    return forbidden not in str(candidate.get("attributes", {}).get("house_rules", ""))


def _constraint_value(requirement: Requirement, ctype: str) -> Any:
    for constraint in _all_constraints(requirement):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    return None


def _all_constraints(requirement: Requirement) -> list[dict[str, Any]]:
    return list(requirement.hard_constraints) + list(requirement.commonsense_constraints)


def _hsc_obj_func(requirement: Requirement) -> dict[str, Any]:
    task_obj = requirement.task_structure.get("obj_func")
    if isinstance(task_obj, dict):
        return task_obj
    source = _hsc_source_workflows()
    index = _hsc_source_index(requirement.id)
    if source is None or index is None or index >= len(source):
        return {}
    obj_func = source[index].get("obj_func") if isinstance(source[index], dict) else None
    return obj_func if isinstance(obj_func, dict) else {}


def _hsc_source_index(requirement_id: str) -> int | None:
    if not requirement_id.startswith("hsc_"):
        return None
    try:
        return int(requirement_id.rsplit("_", 1)[-1])
    except ValueError:
        return None


@lru_cache(maxsize=1)
def _hsc_source_workflows() -> list[dict[str, Any]] | None:
    path = Path("dataset/HSC/source/workflow.json")
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return raw if isinstance(raw, list) else None


@lru_cache(maxsize=1)
def _hsc_embedding_index() -> dict[str, Any] | None:
    embedding_dir = Path("dataset/HSC/embeddings")
    embedding_path = embedding_dir / "hsc_service_embeddings.npy"
    metadata_path = embedding_dir / "hsc_service_metadata.json"
    manifest_path = embedding_dir / "manifest.json"
    if not embedding_path.exists() or not metadata_path.exists():
        return None
    embeddings = np.load(embedding_path)
    with metadata_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    model_path = Path("models/bge-small-en-v1.5")
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        model_path = Path(manifest.get("model") or model_path)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
    return {"embeddings": embeddings, "metadata": metadata, "model_path": model_path}


def _hsc_query_vector(requirement: Requirement, model_path: Path) -> np.ndarray | None:
    model = _hsc_embedding_model(model_path)
    if model is None:
        return None
    query = _hsc_global_query(requirement)
    vector = np.asarray(model.encode([query], normalize_embeddings=True)[0], dtype=np.float32)
    return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)


def _hsc_global_query(requirement: Requirement) -> str:
    return " ".join(
        str(part)
        for part in (
            requirement.query,
            "hard constraints:",
            json.dumps(requirement.hard_constraints, ensure_ascii=False),
            "objective:",
            json.dumps(_hsc_obj_func(requirement), ensure_ascii=False),
        )
        if part
    )


@lru_cache(maxsize=2)
def _hsc_embedding_model(model_path: Path) -> Any:
    if not model_path.exists():
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError:
        return None
    return SentenceTransformer(str(model_path))


@lru_cache(maxsize=1)
def _hsc_global_catalog() -> list[dict[str, Any]]:
    path = Path("dataset/HSC/service_catalog.json")
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    services = []
    for items in raw.get("services_by_function", {}).values():
        services.extend(items)
    return services


def _coarse_function(value: Any) -> str:
    return str(value or "").split("/", 1)[0]
