from __future__ import annotations

from typing import Any

from asc.schemas import Requirement


def heuristic_step(requirement: Requirement, step_spec: dict[str, Any], accepted: list[dict[str, Any]]) -> dict[str, Any]:
    if requirement.dataset.lower() == "hsc":
        set_id = step_spec["candidate_set_id"]
        candidates = requirement.candidate_sets[set_id]["candidates"]
        candidate = max(candidates, key=lambda c: _hsc_score(requirement, c))
        return {
            "step_id": step_spec["step_id"],
            "selected_resource_id": candidate["resource_id"],
            "selected_resource_name": candidate["name"],
            "function": candidate.get("function") or step_spec.get("required_function"),
        }
    return _travel_step(requirement, step_spec, accepted)


def _hsc_score(requirement: Requirement, candidate: dict[str, Any]) -> float:
    attrs = candidate.get("attributes", {})
    score = 0.0
    for constraint in requirement.hard_constraints:
        field = constraint.get("field")
        if not field:
            continue
        value = float(attrs.get(field, 0))
        if constraint.get("operator") in {"<", "<="}:
            score -= value
        else:
            score += value
    return score


def _travel_step(requirement: Requirement, step_spec: dict[str, Any], accepted: list[dict[str, Any]]) -> dict[str, Any]:
    day_index = len(accepted)
    dest = _constraint_value(requirement, "destination")
    origin = _constraint_value(requirement, "origin")
    date = step_spec["date"]
    transport = _first_transport(requirement, date)
    used = _used_resources(accepted)
    restaurants = sorted(_candidates_by_type(requirement, "restaurant"), key=lambda c: c.get("attributes", {}).get("Average Cost", 0))
    attractions = _ordered_unused(_candidates_by_type(requirement, "attraction"), used["attractions"])
    accommodations = sorted(_filtered_accommodations(requirement), key=lambda c: c.get("attributes", {}).get("price", 0))
    accommodation = accommodations[0] if day_index < len(requirement.steps) - 1 and accommodations else None
    meals = _meal_refs(requirement, restaurants, day_index, used["restaurants"])
    return {
        "step_id": step_spec["step_id"],
        "current_city": dest,
        "transportation": _ref(transport) if transport else None,
        "breakfast": meals[0] if day_index > 0 else None,
        "lunch": meals[1],
        "dinner": meals[2],
        "attractions": [_ref(item) for item in attractions[day_index * 2 : day_index * 2 + 2]],
        "accommodation": _ref(accommodation) if accommodation else None,
    }


def _ref(candidate: dict[str, Any] | None) -> dict[str, Any] | None:
    if not candidate:
        return None
    return {"resource_id": candidate["resource_id"], "name": candidate.get("name")}


def _constraint_value(requirement: Requirement, ctype: str) -> Any:
    for constraint in _all_constraints(requirement):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    return None


def _first_transport(requirement: Requirement, date: str) -> dict[str, Any] | None:
    blocked = {c.get("value") for c in _all_constraints(requirement) if c.get("type") == "transportation"}
    choices = []
    for key, candidate_set in requirement.candidate_sets.items():
        if candidate_set.get("candidate_type") != "transportation" or date not in key:
            continue
        for candidate in candidate_set.get("candidates", []):
            if candidate.get("attributes", {}).get("available") is False:
                continue
            mode = candidate.get("mode", "")
            if "no flight" in blocked and mode == "flight":
                continue
            if "no self-driving" in blocked and mode == "self-driving":
                continue
            attrs = candidate.get("attributes", {})
            choices.append((float(attrs.get("Price") or attrs.get("cost") or 0), candidate))
    return min(choices, key=lambda item: item[0])[1] if choices else None


def _meal_refs(
    requirement: Requirement,
    restaurants: list[dict[str, Any]],
    day_index: int,
    used_restaurants: set[Any],
) -> list[dict[str, Any] | None]:
    required = []
    for constraint in _all_constraints(requirement):
        if constraint.get("type") == "cuisine":
            required = list(constraint.get("value") or [])
            break
    chosen: list[dict[str, Any]] = []
    for cuisine in required:
        for candidate in restaurants:
            if (
                candidate.get("resource_id") not in used_restaurants
                and cuisine in str(candidate.get("attributes", {}).get("Cuisines", ""))
                and candidate not in chosen
            ):
                chosen.append(candidate)
                break
    for candidate in restaurants:
        if len(chosen) >= (day_index + 1) * 3:
            break
        if candidate.get("resource_id") not in used_restaurants and candidate not in chosen:
            chosen.append(candidate)
    for candidate in restaurants:
        if len(chosen) >= (day_index + 1) * 3:
            break
        if candidate not in chosen:
            chosen.append(candidate)
    offset = day_index * 3
    day_meals = chosen[offset : offset + 3]
    while len(day_meals) < 3:
        day_meals.append(restaurants[len(day_meals) % len(restaurants)] if restaurants else None)
    return [_ref(item) for item in day_meals]


def _ordered_unused(candidates: list[dict[str, Any]], used_ids: set[Any]) -> list[dict[str, Any]]:
    unused = [candidate for candidate in candidates if candidate.get("resource_id") not in used_ids]
    used = [candidate for candidate in candidates if candidate.get("resource_id") in used_ids]
    return unused + used


def _used_resources(steps: list[dict[str, Any]]) -> dict[str, set[Any]]:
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


def _resource_id(ref: Any) -> Any:
    if ref in (None, "", "-"):
        return None
    if isinstance(ref, dict):
        return ref.get("resource_id")
    return ref


def _filtered_accommodations(requirement: Requirement) -> list[dict[str, Any]]:
    candidates = _candidates_by_type(requirement, "accommodation")
    room_rule = _constraint_value(requirement, "room_type")
    house_rule = _constraint_value(requirement, "house_rule")
    return [
        candidate
        for candidate in candidates
        if _room_type_ok(candidate, room_rule) and _house_rule_ok(candidate, house_rule)
    ] or candidates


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


def _candidates_by_type(requirement: Requirement, candidate_type: str) -> list[dict[str, Any]]:
    out = []
    for candidate_set in requirement.candidate_sets.values():
        if candidate_set.get("candidate_type") == candidate_type:
            out.extend(candidate_set.get("candidates", []))
    return out


def _all_constraints(requirement: Requirement) -> list[dict[str, Any]]:
    return list(requirement.hard_constraints) + list(getattr(requirement, "commonsense_constraints", []))
