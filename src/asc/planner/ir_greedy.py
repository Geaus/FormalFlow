from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from asc.schemas import Requirement


HSC_OBJECTIVE = (
    {"field": "normalized_downloads", "weight": 0.45, "direction": "maximize"},
    {"field": "normalized_likes", "weight": 0.2, "direction": "maximize"},
    {"field": "reliabilities", "weight": 0.2, "direction": "maximize"},
    {"field": "successabilities", "weight": 0.15, "direction": "maximize"},
)


class IRGreedyGrounder:
    def ground(self, requirement: Requirement, ir: dict[str, Any]) -> dict[str, Any]:
        dataset = requirement.dataset.lower()
        if dataset == "hsc":
            return self._ground_hsc(requirement, ir)
        if dataset == "travelplanner":
            return self._ground_travel(requirement, ir)
        return {"status": "unknown", "backend": "greedy", "violations": [f"Unsupported dataset: {requirement.dataset}"], "steps": []}

    def _ground_hsc(self, requirement: Requirement, ir: dict[str, Any]) -> dict[str, Any]:
        catalog = _hsc_catalog()
        if not catalog:
            return {"status": "unsat", "backend": "greedy", "violations": ["Missing HSC service catalog."], "steps": []}
        functions = _hsc_ir_functions(ir)
        steps = []
        used: set[str] = set()
        for spec in requirement.steps:
            coarse = functions.get(spec.get("step_id"))
            if not coarse:
                coarse = str(spec.get("required_function") or "").split("/", 1)[0]
            candidates = [item for item in catalog.get(str(coarse), []) if str(item.get("resource_id")) not in used]
            if not candidates:
                return {
                    "status": "unsat",
                    "backend": "greedy",
                    "reason": "missing_candidates",
                    "violations": [f"No HSC candidates for {spec.get('step_id')} with coarse function {coarse}."],
                    "steps": steps,
                }
            candidate = max(candidates, key=lambda item: _hsc_score(ir, item))
            used.add(str(candidate.get("resource_id")))
            steps.append(
                {
                    "step_id": spec.get("step_id"),
                    "selected_resource_id": candidate.get("resource_id"),
                    "selected_resource_name": candidate.get("name"),
                    "function": candidate.get("function") or coarse,
                }
            )
        return {"status": "sat", "backend": "greedy", "violations": [], "steps": steps, "facts": {"strategy": "ir_greedy_hsc"}}

    def _ground_travel(self, requirement: Requirement, ir: dict[str, Any]) -> dict[str, Any]:
        ctx = _TravelGreedyContext(requirement, ir)
        validation = ctx.validate()
        if validation:
            return {"status": "unsat", "backend": "greedy", "violations": validation, "steps": []}
        steps = []
        for day_index, spec in enumerate(requirement.steps):
            transport = ctx.choose_transportation(day_index, spec)
            breakfast = None if ctx.is_departure_day(day_index) else ctx.choose_restaurant(day_index, None)
            lunch = None if ctx.is_departure_or_return_day(day_index) else ctx.choose_restaurant(day_index, ctx.next_required_cuisine())
            dinner = None if ctx.is_return_day(day_index) else ctx.choose_restaurant(day_index, ctx.next_required_cuisine())
            accommodation = ctx.choose_accommodation(day_index) if day_index < len(requirement.steps) - 1 else None
            steps.append(
                {
                    "step_id": spec.get("step_id"),
                    "current_city": ctx.service_city(day_index),
                    "transportation": _ref(transport),
                    "breakfast": _ref(breakfast),
                    "lunch": _ref(lunch),
                    "dinner": _ref(dinner),
                    "attractions": [_ref(item) for item in (ctx.choose_attraction(day_index), ctx.choose_attraction(day_index)) if item],
                    "accommodation": _ref(accommodation),
                }
            )
        return {"status": "sat", "backend": "greedy", "violations": [], "steps": steps, "facts": {"strategy": "ir_greedy_travel"}}


def _hsc_ir_functions(ir: dict[str, Any]) -> dict[Any, str]:
    out = {}
    for stage in ir.get("workflow") or []:
        for step in stage.get("steps") or []:
            out[step.get("step_id")] = str(step.get("function") or "").split("/", 1)[0]
    return out


def _hsc_score(ir: dict[str, Any], candidate: dict[str, Any]) -> float:
    attrs = candidate.get("attributes", {})
    objective = ir.get("objective") or HSC_OBJECTIVE
    score = 0.0
    for item in objective if isinstance(objective, list) else HSC_OBJECTIVE:
        field = item.get("field")
        if not field:
            continue
        value = float(attrs.get(field, 0.0) or 0.0)
        weight = float(item.get("weight", 1.0) or 1.0)
        score += weight * (-value if item.get("direction") == "minimize" else value)
    for constraint in ir.get("hard_constraints") or []:
        field = constraint.get("field")
        if not field:
            continue
        value = float(attrs.get(field, 0.0) or 0.0)
        target = float(constraint.get("value", 0.0) or 0.0)
        op = constraint.get("operator")
        if op in {">", ">="}:
            score += 0.25 if value >= target else -(target - value)
        elif op in {"<", "<="}:
            score += 0.25 if value <= target else -(value - target)
    return score


@lru_cache(maxsize=1)
def _hsc_catalog() -> dict[str, list[dict[str, Any]]]:
    path = Path("dataset/HSC/service_catalog.json")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {str(function): list(items) for function, items in raw.get("services_by_function", raw).items()}


class _TravelGreedyContext:
    def __init__(self, requirement: Requirement, ir: dict[str, Any]):
        self.requirement = requirement
        self.ir = ir
        constraints = ir.get("constraints") or {}
        self.people = int(_ir_value(ir, requirement, "people_number", ir_key="people", default=1) or 1)
        self.origin = str(_ir_value(ir, requirement, "origin", ir_key="origin", default="") or "")
        self.destination = str(_ir_value(ir, requirement, "destination", ir_key="destination", default="") or "")
        self.budget = _ir_value(ir, requirement, "budget")
        self.required_cuisines = [str(item) for item in constraints.get("required_cuisines") or _constraint_values(ir, requirement, "cuisine") if item]
        self.transport_bans = {str(item) for item in constraints.get("transportation") or _constraint_values(ir, requirement, "transportation")}
        self.room_type = _canonical_room_type(_ir_value(ir, requirement, "room_type"))
        self.house_rule = _canonical_house_rule(_ir_value(ir, requirement, "house_rule"))
        self.route_legs = self._route_legs()
        self.day_cities = self._day_cities()
        self.cuisine_index = 0
        self.used_restaurants: set[Any] = set()
        self.used_attractions: set[Any] = set()

    def validate(self) -> list[str]:
        if self.requirement.steps and not self.day_cities:
            return ["Could not infer route/city state for greedy TravelPlanner grounding."]
        return []

    def service_city(self, day_index: int) -> str | None:
        if 0 <= day_index < len(self.day_cities):
            return self.day_cities[day_index]
        return self.destination or None

    def is_departure_day(self, day_index: int) -> bool:
        leg = self._leg_for_day(day_index)
        return bool(leg and _norm(leg.get("from")) == _norm(self.origin))

    def is_return_day(self, day_index: int) -> bool:
        leg = self._leg_for_day(day_index)
        return bool(leg and _norm(leg.get("to")) == _norm(self.origin))

    def is_departure_or_return_day(self, day_index: int) -> bool:
        return self.is_departure_day(day_index) or self.is_return_day(day_index)

    def choose_transportation(self, day_index: int, spec: dict[str, Any]) -> dict[str, Any] | None:
        leg = self._leg_for_day(day_index)
        if not leg:
            return None
        choices = []
        for key, candidate_set in self.requirement.candidate_sets.items():
            if candidate_set.get("candidate_type") != "transportation":
                continue
            if leg.get("date") and leg["date"] not in key and not key.endswith(":ground"):
                continue
            if f"{leg['from']}->{leg['to']}" not in key:
                continue
            for candidate in candidate_set.get("candidates", []):
                if self._transport_ok(candidate):
                    choices.append(candidate)
        return min(choices, key=lambda item: _cost(item, "transportation", self.people), default=None)

    def choose_restaurant(self, day_index: int, cuisine: str | None) -> dict[str, Any] | None:
        candidates = self._by_type_city("restaurant", self.service_city(day_index))
        fresh = [item for item in candidates if item.get("resource_id") not in self.used_restaurants]
        if cuisine:
            preferred = [item for item in fresh if cuisine.lower() in str(item.get("attributes", {}).get("Cuisines", "")).lower()]
        else:
            preferred = fresh
        choice = min(preferred or fresh or candidates, key=lambda item: _cost(item, "restaurant", self.people), default=None)
        if choice:
            self.used_restaurants.add(choice.get("resource_id"))
        return choice

    def choose_attraction(self, day_index: int) -> dict[str, Any] | None:
        candidates = self._by_type_city("attraction", self.service_city(day_index))
        pool = [item for item in candidates if item.get("resource_id") not in self.used_attractions] or candidates
        choice = pool[0] if pool else None
        if choice:
            self.used_attractions.add(choice.get("resource_id"))
        return choice

    def choose_accommodation(self, day_index: int) -> dict[str, Any] | None:
        nights = max(0, len(self.requirement.steps) - 1)
        candidates = [
            item
            for item in self._by_type_city("accommodation", self.service_city(day_index))
            if float(item.get("attributes", {}).get("minimum nights") or 1) <= nights
            and _room_type_ok(item, self.room_type)
            and _house_rule_ok(item, self.house_rule)
        ]
        return min(candidates, key=lambda item: _cost(item, "accommodation", self.people), default=None)

    def next_required_cuisine(self) -> str | None:
        if not self.required_cuisines:
            return None
        value = self.required_cuisines[self.cuisine_index % len(self.required_cuisines)]
        self.cuisine_index += 1
        return value

    def _transport_ok(self, candidate: dict[str, Any]) -> bool:
        attrs = candidate.get("attributes", {})
        if attrs.get("available") is False or attrs.get("raw") == "No valid information.":
            return False
        mode = candidate.get("mode")
        if "no flight" in self.transport_bans and mode == "flight":
            return False
        if "no self-driving" in self.transport_bans and mode == "self-driving":
            return False
        return True

    def _by_type_city(self, ctype: str, city: str | None) -> list[dict[str, Any]]:
        out = []
        for candidate_set in self.requirement.candidate_sets.values():
            if candidate_set.get("candidate_type") != ctype:
                continue
            if city and candidate_set.get("city") and _norm(candidate_set.get("city")) != _norm(city):
                continue
            out.extend(candidate_set.get("candidates", []))
        return out

    def _route_legs(self) -> list[dict[str, Any]]:
        dates = set(str(item) for item in (self.ir.get("dates") or []) if item)
        if not dates:
            dates = {str(step.get("date")) for step in self.requirement.steps if step.get("date")}
        step_dates = {spec.get("date"): index for index, spec in enumerate(self.requirement.steps)}
        legs = {}
        for key, candidate_set in self.requirement.candidate_sets.items():
            if candidate_set.get("candidate_type") != "transportation":
                continue
            parsed = _parse_transport_key(key)
            if not parsed:
                continue
            origin, destination, date = parsed
            if date == "ground" or (dates and date not in dates) or date not in step_dates:
                continue
            if self.origin and _norm(origin) != _norm(self.origin) and self.destination and _norm(destination) != _norm(self.origin):
                continue
            if self.destination and _norm(destination) != _norm(self.destination) and _norm(origin) != _norm(self.destination):
                continue
            legs[(step_dates[date], origin, destination, date)] = {"day_index": step_dates[date], "from": origin, "to": destination, "date": date}
        return [legs[key] for key in sorted(legs)]

    def _day_cities(self) -> list[str]:
        if not self.requirement.steps:
            return []
        by_day = {leg["day_index"]: leg for leg in self.route_legs}
        current = self.origin or self.destination
        out = []
        for day_index in range(len(self.requirement.steps)):
            leg = by_day.get(day_index)
            if leg:
                if _norm(leg["to"]) == _norm(self.origin):
                    out.append(leg["from"])
                    current = leg["to"]
                else:
                    current = leg["to"]
                    out.append(current)
            else:
                out.append(current or self.destination)
        return out

    def _leg_for_day(self, day_index: int) -> dict[str, Any] | None:
        for leg in self.route_legs:
            if leg["day_index"] == day_index:
                return leg
        return None


def _ir_value(ir: dict[str, Any], requirement: Requirement, ctype: str, *, ir_key: str | None = None, default: Any = None) -> Any:
    key = ir_key or ctype
    if ir.get(key) not in (None, "", []):
        return ir.get(key)
    constraints = ir.get("constraints") or {}
    if constraints.get(key) not in (None, "", []):
        return constraints.get(key)
    for constraint in list(ir.get("hard_constraints") or []) + list(ir.get("commonsense_constraints") or []):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    for constraint in list(requirement.hard_constraints) + list(requirement.commonsense_constraints):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    return default


def _constraint_values(ir: dict[str, Any], requirement: Requirement, ctype: str) -> list[Any]:
    values = []
    for constraint in list(ir.get("hard_constraints") or []) + list(ir.get("commonsense_constraints") or []):
        if constraint.get("type") == ctype:
            value = constraint.get("value")
            values.extend(value if isinstance(value, list) else [value])
    if values:
        return values
    for constraint in list(requirement.hard_constraints) + list(requirement.commonsense_constraints):
        if constraint.get("type") == ctype:
            value = constraint.get("value")
            values.extend(value if isinstance(value, list) else [value])
    return values


def _cost(candidate: dict[str, Any], field: str, people: int) -> float:
    attrs = candidate.get("attributes", {})
    if field == "transportation":
        return float(attrs.get("Price") or attrs.get("cost") or 0) * people
    if field == "restaurant":
        return float(attrs.get("Average Cost") or 0) * people
    if field == "accommodation":
        occupancy = float(attrs.get("maximum occupancy") or people or 1)
        return float(attrs.get("price") or 0) * math.ceil(people / occupancy)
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


def _canonical_room_type(value: Any) -> str | None:
    if value in (None, ""):
        return None
    return str(value).lower()


def _canonical_house_rule(value: Any) -> str | None:
    if value in (None, ""):
        return None
    return str(value).lower()


def _parse_transport_key(key: str) -> tuple[str, str, str] | None:
    if not key.startswith("transportation:") or "->" not in key:
        return None
    route_date = key.removeprefix("transportation:")
    route, _, date = route_date.rpartition(":")
    origin, sep, destination = route.partition("->")
    if not sep:
        return None
    return origin, destination, date


def _norm(value: Any) -> str:
    return str(value or "").strip().lower()
