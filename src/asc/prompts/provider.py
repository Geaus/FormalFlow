from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from asc.schemas import Requirement


class PromptProvider:
    def __init__(self, prompt_dir: str | Path = "prompts"):
        self.prompt_dir = Path(prompt_dir)

    def system_prompt(self, dataset: str) -> str:
        name = dataset.lower()
        if name == "travelplanner":
            path = self.prompt_dir / "travelplanner_system.md"
        elif name == "hsc":
            path = self.prompt_dir / "hsc_system.md"
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")
        return path.read_text(encoding="utf-8")

    def step_messages(
        self,
        requirement: Requirement,
        accepted_steps: list[dict[str, Any]],
        next_step_spec: dict[str, Any],
        feedback: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        used_resources = used_resources_summary(accepted_steps)
        candidate_summary = summarize_candidates(requirement, next_step_spec, used_resources)
        allowed_names = allowed_candidate_names(requirement, next_step_spec)
        payload = {
            "requirement_id": requirement.id,
            "query": requirement.query,
            "hard_constraints": requirement.hard_constraints,
            "commonsense_constraints": requirement.commonsense_constraints,
            "budget_state": budget_state(requirement, accepted_steps),
            "used_resources": serializable_used_resources(used_resources) if requirement.dataset.lower() == "travelplanner" else None,
            "output_schema": requirement.output_schema,
            "next_step_spec": next_step_spec,
            "allowed_candidate_names_for_this_step": allowed_names,
            "strict_contract": strict_step_contract(requirement, next_step_spec),
            "accepted_steps": accepted_steps,
            "latest_solver_feedback": feedback[-3:],
            "candidate_summary_for_next_step": candidate_summary,
        }
        return [
            {"role": "system", "content": self.system_prompt(requirement.dataset)},
            {
                "role": "user",
                "content": "Example only. Produce one valid JSON step using the provided example candidate names.",
            },
            {
                "role": "assistant",
                "content": json.dumps(dynamic_few_shot(requirement, next_step_spec), ensure_ascii=False),
            },
            {
                "role": "user",
                "content": (
                    "Think about the latest SMT observation internally, then generate exactly one repaired next planning step as JSON. "
                    "If latest_solver_feedback contains violation_details, avoid the named resource_ids, fields, and metrics that caused the violation. "
                    "Candidate names are enough when copied exactly; the system will map exact names to ids. "
                    "The selected name must be copied from allowed_candidate_names_for_this_step, not from the examples. "
                    "Do not wrap it in markdown.\n\n"
                    + json.dumps(payload, ensure_ascii=False, indent=2)
                ),
            },
        ]


def summarize_candidates(
    requirement: Requirement,
    step_spec: dict[str, Any],
    used_resources: dict[str, set[Any]] | None = None,
) -> dict[str, Any]:
    if requirement.dataset.lower() == "hsc":
        set_id = step_spec.get("candidate_set_id") or step_spec.get("step_id")
        return {set_id: _compact_set(requirement.candidate_sets.get(set_id, {}))}

    city = _destination(requirement)
    date = step_spec.get("date")
    step_id = str(step_spec.get("step_id", ""))
    keys: list[str] = []
    for key, value in requirement.candidate_sets.items():
        ctype = value.get("candidate_type")
        if ctype in {"restaurant", "attraction", "accommodation"} and (not city or key.endswith(f":{city}")):
            keys.append(key)
        elif ctype == "transportation" and date and date in key:
            keys.append(key)
        elif ctype == "transportation" and (step_id.endswith("_1") or step_id.endswith("_3")) and key.endswith(":ground"):
            keys.append(key)
    return {key: _compact_set(requirement.candidate_sets[key], used_resources=used_resources) for key in keys}


def strict_step_contract(requirement: Requirement, step_spec: dict[str, Any]) -> dict[str, Any]:
    if requirement.dataset.lower() == "hsc":
        set_id = step_spec.get("candidate_set_id") or step_spec.get("step_id")
        candidate_set = requirement.candidate_sets.get(set_id, {})
        return {
            "step_id_must_equal": step_spec.get("step_id"),
            "function_must_equal": step_spec.get("required_function"),
            "selected_resource_name_must_be_one_of": [item.get("name") for item in candidate_set.get("candidates", [])],
            "selected_resource_id_optional_if_name_is_exact": True,
            "output_template": {
                "step_id": step_spec.get("step_id"),
                "selected_resource_name": "<copy the matching candidate name>",
            },
        }
    return {
        "step_id_must_equal": step_spec.get("step_id"),
        "date": step_spec.get("date"),
        "current_city_must_be_activity_city": _destination(requirement),
        "transportation_field_should_describe_inter_city_travel": True,
        "resource_ids_must_come_from_candidate_summary": True,
    }


def allowed_candidate_names(requirement: Requirement, step_spec: dict[str, Any]) -> list[str]:
    if requirement.dataset.lower() == "hsc":
        set_id = step_spec.get("candidate_set_id") or step_spec.get("step_id")
        return [item.get("name") for item in requirement.candidate_sets.get(set_id, {}).get("candidates", [])]

    names = []
    for candidate_set in summarize_candidates(requirement, step_spec).values():
        names.extend(item.get("name") for item in candidate_set.get("candidates", []))
    return [name for name in names if name]


def dynamic_few_shot(requirement: Requirement, step_spec: dict[str, Any]) -> dict[str, Any]:
    if requirement.dataset.lower() == "hsc":
        set_id = step_spec.get("candidate_set_id") or step_spec.get("step_id")
        candidates = requirement.candidate_sets.get(set_id, {}).get("candidates", [])
        candidate = _best_hsc_example_candidate(requirement, candidates)
        return {
            "step_id": step_spec.get("step_id"),
            "selected_resource_name": candidate.get("name") if candidate else "",
        }

    names = allowed_candidate_names(requirement, step_spec)
    meal = names[0] if names else ""
    return {
        "step_id": step_spec.get("step_id"),
        "current_city": "<current city from query>",
        "transportation": {"name": names[0]} if names else None,
        "breakfast": None,
        "lunch": {"name": meal} if meal else None,
        "dinner": {"name": meal} if meal else None,
        "attractions": [],
        "accommodation": {"name": names[-1]} if names else None,
    }


def _best_hsc_example_candidate(requirement: Requirement, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    def score(candidate: dict[str, Any]) -> float:
        attrs = candidate.get("attributes", {})
        total = 0.0
        for constraint in requirement.hard_constraints:
            field = constraint.get("field")
            if not field:
                continue
            value = float(attrs.get(field, 0))
            total += -value if constraint.get("operator") in {"<", "<="} else value
        return total
    return max(candidates, key=score)


def _compact_set(
    candidate_set: dict[str, Any],
    limit: int = 40,
    used_resources: dict[str, set[Any]] | None = None,
) -> dict[str, Any]:
    candidates = sorted(
        candidate_set.get("candidates", []),
        key=lambda item: _candidate_rank(candidate_set, item, used_resources),
    )
    compact = []
    for candidate in candidates[:limit]:
        attrs = candidate.get("attributes", {})
        compact.append(
            {
                "resource_id": candidate.get("resource_id"),
                "name": candidate.get("name"),
                "function": candidate.get("function"),
                "mode": candidate.get("mode"),
                "estimated_cost": _candidate_cost(candidate_set, candidate),
                "already_used": _is_used(candidate_set, candidate, used_resources),
                "attributes": attrs,
            }
        )
    return {
        "candidate_type": candidate_set.get("candidate_type"),
        "required_function": candidate_set.get("required_function"),
        "city": candidate_set.get("city"),
        "candidate_count": len(candidates),
        "candidates": compact,
    }


def _destination(requirement: Requirement) -> str | None:
    for constraint in list(requirement.hard_constraints) + list(getattr(requirement, "commonsense_constraints", [])):
        if constraint.get("type") == "destination":
            return constraint.get("value")
    return None


def budget_state(requirement: Requirement, accepted_steps: list[dict[str, Any]]) -> dict[str, Any] | None:
    if requirement.dataset.lower() != "travelplanner":
        return None
    budget = None
    people = 1
    for constraint in list(requirement.hard_constraints) + list(getattr(requirement, "commonsense_constraints", [])):
        if constraint.get("type") == "budget":
            budget = float(constraint.get("value"))
        elif constraint.get("type") == "people_number":
            people = int(constraint.get("value") or 1)
    current_cost = _selected_cost(requirement, accepted_steps, people)
    return {
        "budget": budget,
        "current_grounded_cost": current_cost,
        "remaining_budget": None if budget is None else budget - current_cost,
        "accepted_step_count": len(accepted_steps),
        "total_step_count": len(requirement.steps),
    }


def used_resources_summary(steps: list[dict[str, Any]]) -> dict[str, set[Any]]:
    restaurants: set[Any] = set()
    attractions: set[Any] = set()
    for step in steps:
        for field in ("breakfast", "lunch", "dinner"):
            rid = _resource_id(step.get(field))
            if rid is not None:
                restaurants.add(rid)
        for ref in step.get("attractions") or []:
            rid = _resource_id(ref)
            if rid is not None:
                attractions.add(rid)
    return {"restaurants": restaurants, "attractions": attractions}


def serializable_used_resources(used_resources: dict[str, set[Any]]) -> dict[str, list[Any]]:
    return {key: sorted(values, key=str) for key, values in used_resources.items()}


def _selected_cost(requirement: Requirement, steps: list[dict[str, Any]], people: int) -> float:
    index = {}
    for candidate_set in requirement.candidate_sets.values():
        for candidate in candidate_set.get("candidates", []):
            index[candidate.get("resource_id")] = (candidate_set, candidate)
            index[str(candidate.get("resource_id"))] = (candidate_set, candidate)
    total = 0.0
    for step in steps:
        for field in ("transportation", "breakfast", "lunch", "dinner", "accommodation"):
            ref = step.get(field)
            rid = ref.get("resource_id") if isinstance(ref, dict) else ref
            if rid in (None, "", "-") or rid not in index:
                continue
            candidate_set, candidate = index[rid]
            total += _candidate_cost(candidate_set, candidate, people)
    return total


def _candidate_cost(candidate_set: dict[str, Any], candidate: dict[str, Any], people: int = 1) -> float:
    attrs = candidate.get("attributes", {})
    if attrs.get("available") is False:
        return float("inf")
    ctype = candidate_set.get("candidate_type")
    if ctype == "transportation":
        return float(attrs.get("Price") or attrs.get("cost") or 0) * people
    if ctype == "restaurant":
        return float(attrs.get("Average Cost") or 0) * people
    if ctype == "accommodation":
        occupancy = float(attrs.get("maximum occupancy") or people or 1)
        rooms = math.ceil(people / occupancy) if occupancy else 1
        return float(attrs.get("price") or 0) * rooms
    return 0.0


def _candidate_rank(
    candidate_set: dict[str, Any],
    candidate: dict[str, Any],
    used_resources: dict[str, set[Any]] | None,
) -> float:
    cost = _candidate_cost(candidate_set, candidate)
    return cost + (10000.0 if _is_used(candidate_set, candidate, used_resources) else 0.0)


def _is_used(candidate_set: dict[str, Any], candidate: dict[str, Any], used_resources: dict[str, set[Any]] | None) -> bool:
    if not used_resources:
        return False
    ctype = candidate_set.get("candidate_type")
    rid = candidate.get("resource_id")
    if ctype == "restaurant":
        return rid in used_resources.get("restaurants", set())
    if ctype == "attraction":
        return rid in used_resources.get("attractions", set())
    return False


def _resource_id(ref: Any) -> Any:
    if ref in (None, "", "-"):
        return None
    if isinstance(ref, dict):
        return ref.get("resource_id")
    return ref
