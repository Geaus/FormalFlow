from __future__ import annotations

import math
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from asc.schemas import Requirement


class IRSolver:
    def __init__(self, hsc_catalog_path: str | Path | None = None, hsc_top_k_schedule: tuple[int | None, ...] | None = None) -> None:
        try:
            import z3  # type: ignore
        except ModuleNotFoundError:
            z3 = None
        self.z3 = z3
        self.hsc_catalog_path = Path(hsc_catalog_path or "dataset/HSC/service_catalog.json")
        self.hsc_top_k_schedule = hsc_top_k_schedule or (50, 100, 200, None)

    @property
    def backend(self) -> str:
        return "z3" if self.z3 is not None else "python-fallback"

    def solve(self, requirement: Requirement, ir: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        dataset = requirement.dataset.lower()
        if dataset == "hsc":
            return _with_elapsed(self._solve_hsc(requirement, ir), started)
        if dataset == "travelplanner":
            return _with_elapsed(self._solve_travel(requirement, ir), started)
        return _with_elapsed({"status": "unknown", "backend": self.backend, "violations": [f"Unsupported dataset: {requirement.dataset}"], "steps": []}, started)

    def _solve_hsc(self, requirement: Requirement, ir: dict[str, Any]) -> dict[str, Any]:
        strict_result: dict[str, Any] | None = None
        for top_k in self.hsc_top_k_schedule:
            result = self._solve_hsc_once(requirement, ir, top_k=top_k)
            if result.get("status") == "sat":
                return result
            if result.get("reason") == "missing_candidates":
                return result
            strict_result = result
        result["attempted_top_k"] = [item if item is not None else "all" for item in self.hsc_top_k_schedule]
        relaxed = self._solve_hsc_relaxed(requirement, ir, strict_result or result)
        if relaxed.get("status") == "sat":
            return relaxed
        return result

    def _solve_hsc_relaxed(self, requirement: Requirement, ir: dict[str, Any], strict_result: dict[str, Any]) -> dict[str, Any]:
        hard_constraints = list(ir.get("hard_constraints") or [])
        if not hard_constraints:
            return strict_result
        relaxed_constraints = _hsc_relaxation_candidates(strict_result, hard_constraints) or hard_constraints
        relaxed_ir = dict(ir)
        relaxed_ir["hard_constraints"] = [constraint for constraint in hard_constraints if constraint not in relaxed_constraints]
        relaxed = self._solve_hsc_once(requirement, relaxed_ir, top_k=None)
        if relaxed.get("status") != "sat" and relaxed_ir["hard_constraints"]:
            relaxed_ir = dict(ir)
            relaxed_ir["hard_constraints"] = []
            relaxed_constraints = hard_constraints
            relaxed = self._solve_hsc_once(requirement, relaxed_ir, top_k=None)
        if relaxed.get("status") == "sat":
            relaxed["relaxed_constraints"] = relaxed_constraints
            relaxed["strict_solver_result"] = strict_result
        return relaxed

    def _solve_hsc_once(self, requirement: Requirement, ir: dict[str, Any], top_k: int | None) -> dict[str, Any]:
        if self.z3 is None:
            return self._solve_hsc_greedy(requirement, ir, top_k=top_k)
        z3 = self.z3
        opt = z3.Solver()
        opt.set("timeout", 10000)
        choice_vars = []
        workflow_functions = _hsc_ir_functions(ir)
        for index, spec in enumerate(requirement.steps):
            candidates = _hsc_candidates_for_spec(requirement, spec, workflow_functions.get(spec.get("step_id")), self.hsc_catalog_path, top_k)
            if not candidates:
                return _unsat(
                    self.backend,
                    f"No candidates for {spec.get('step_id')} with coarse function {workflow_functions.get(spec.get('step_id'))}.",
                    [
                        {
                            "domain": "HSC",
                            "step_id": spec.get("step_id"),
                            "selected_function": workflow_functions.get(spec.get("step_id")),
                            "message": f"No candidates for {spec.get('step_id')}.",
                        }
                    ],
                    reason="missing_candidates",
                )
            var = z3.Int(f"hsc_choice_{index}")
            opt.add(var >= 0, var < len(candidates))
            choice_vars.append((spec, var, candidates))

        bound_violation = _hsc_bound_violation(ir.get("hard_constraints") or requirement.hard_constraints, choice_vars)
        if bound_violation:
            return _unsat(
                self.backend,
                "No HSC service assignment satisfies IR constraints.",
                [bound_violation],
                reason="constraint_unsat",
            )

        n = len(requirement.steps)
        for constraint in ir.get("hard_constraints") or requirement.hard_constraints:
            if constraint.get("scope") != "plan_average" or not constraint.get("field"):
                continue
            field = constraint["field"]
            expr = z3.RealVal(0)
            for _spec, var, candidates in choice_vars:
                value_expr = z3.RealVal(0)
                for idx, candidate in enumerate(candidates):
                    value = candidate.get("attributes", {}).get(field, 0)
                    value_expr += z3.If(var == idx, z3.RealVal(str(value)), z3.RealVal(0))
                expr += value_expr
            avg = expr / n
            target = z3.RealVal(str(constraint["value"]))
            _add_compare(opt, avg, constraint["operator"], target)

        status = opt.check()
        if status == z3.unknown:
            return {
                "status": "unknown",
                "backend": self.backend,
                "violations": ["HSC solver timed out or returned unknown under current candidate budget."],
                "violation_details": [
                    {
                        "domain": "HSC",
                        "top_k": top_k or "all",
                        "candidate_counts": {spec.get("step_id"): len(candidates) for spec, _var, candidates in choice_vars},
                        "message": str(opt.reason_unknown()),
                    }
                ],
                "reason": "solver_unknown",
                "steps": [],
            }
        if status != z3.sat:
            return _unsat(
                self.backend,
                "No HSC service assignment satisfies IR constraints.",
                [
                    {
                        "domain": "HSC",
                        "top_k": top_k or "all",
                        "candidate_counts": {spec.get("step_id"): len(candidates) for spec, _var, candidates in choice_vars},
                        "message": "No assignment under current top-k candidate budget.",
                    }
                ],
                reason="constraint_unsat",
            )
        model = opt.model()
        steps = []
        for spec, var, candidates in choice_vars:
            candidate = candidates[model.eval(var).as_long()]
            steps.append(_hsc_step(spec, candidate))
        return {
            "status": "sat",
            "backend": self.backend,
            "violations": [],
            "steps": steps,
            "facts": {
                "hsc_candidate_source": "service_catalog" if _load_hsc_catalog(self.hsc_catalog_path) else "requirement_candidate_sets",
                "hsc_top_k": top_k or "all",
                "hsc_candidate_counts": {spec.get("step_id"): len(candidates) for spec, _var, candidates in choice_vars},
            },
        }

    def _solve_hsc_greedy(self, requirement: Requirement, ir: dict[str, Any], top_k: int | None) -> dict[str, Any]:
        steps = []
        workflow_functions = _hsc_ir_functions(ir)
        choice_specs = []
        for spec in requirement.steps:
            candidates = _hsc_candidates_for_spec(requirement, spec, workflow_functions.get(spec.get("step_id")), self.hsc_catalog_path, top_k)
            if not candidates:
                return _unsat(
                    self.backend,
                    f"No candidates for {spec.get('step_id')} with coarse function {workflow_functions.get(spec.get('step_id'))}.",
                    [{"domain": "HSC", "step_id": spec.get("step_id"), "selected_function": workflow_functions.get(spec.get("step_id"))}],
                    reason="missing_candidates",
                )
            choice_specs.append((spec, None, candidates))
            steps.append(_hsc_step(spec, max(candidates, key=lambda c: _hsc_score(ir, requirement, c))))
        bound_violation = _hsc_bound_violation(ir.get("hard_constraints") or requirement.hard_constraints, choice_specs)
        if bound_violation:
            return _unsat(self.backend, "No HSC service assignment satisfies IR constraints.", [bound_violation], reason="constraint_unsat")
        return {"status": "sat", "backend": self.backend, "violations": [], "steps": steps, "facts": {"hsc_top_k": top_k or "all"}}

    def _solve_travel(self, requirement: Requirement, ir: dict[str, Any]) -> dict[str, Any]:
        if self.z3 is None:
            return _unsat(self.backend, "z3 is required for TravelPlanner IR solving.")
        strict = self._solve_travel_with_diversity(requirement, ir, enforce_diversity=True)
        if strict.get("status") == "sat":
            return strict
        relaxed = self._solve_travel_with_diversity(requirement, ir, enforce_diversity=False)
        if relaxed.get("status") == "sat":
            relaxed["relaxed_constraints"] = ["diverse_restaurants", "diverse_attractions"]
            relaxed["strict_solver_result"] = strict
            return relaxed
        hard_relaxed = self._solve_travel_relaxed_hard(requirement, ir, strict)
        if hard_relaxed.get("status") == "sat":
            return hard_relaxed
        relaxed["strict_solver_result"] = strict
        return relaxed

    def _solve_travel_relaxed_hard(self, requirement: Requirement, ir: dict[str, Any], strict: dict[str, Any]) -> dict[str, Any]:
        hard_constraints = list(ir.get("hard_constraints") or [])
        budget_constraints = [constraint for constraint in hard_constraints if constraint.get("type") == "budget"]
        if not budget_constraints:
            return strict
        relaxed_ir = dict(ir)
        relaxed_ir["hard_constraints"] = [constraint for constraint in hard_constraints if constraint.get("type") != "budget"]
        constraints = dict(relaxed_ir.get("constraints") or {})
        constraints["budget"] = None
        relaxed_ir["constraints"] = constraints
        relaxed = self._solve_travel_with_diversity(requirement, relaxed_ir, enforce_diversity=False)
        if relaxed.get("status") == "sat":
            relaxed["relaxed_constraints"] = budget_constraints
            relaxed["strict_solver_result"] = strict
        return relaxed

    def _solve_travel_with_diversity(self, requirement: Requirement, ir: dict[str, Any], enforce_diversity: bool) -> dict[str, Any]:
        z3 = self.z3
        data = _TravelProblem(requirement, ir, enforce_diversity=enforce_diversity)
        validation = data.validate()
        if validation:
            return {"status": "unsat", "backend": self.backend, "violations": validation, "violation_details": [{"message": item} for item in validation], "steps": []}

        opt = z3.Solver()
        opt.set("timeout", 10000)
        cost_terms = []
        selections: dict[str, list[tuple[Any, dict[str, Any], str]]] = {}

        def add_choice(name: str, candidates: list[dict[str, Any]], field: str) -> Any:
            var = z3.Int(name)
            opt.add(var >= 0, var < len(candidates))
            selections[name] = [(idx, candidate, field) for idx, candidate in enumerate(candidates)]
            cost = z3.RealVal(0)
            for idx, candidate in enumerate(candidates):
                cost += z3.If(var == idx, z3.RealVal(str(data.cost(candidate, field))), z3.RealVal(0))
            cost_terms.append(cost)
            return var

        transport_vars = {}
        for index, spec in data.transport_specs:
            choices = data.transport_candidates(spec)
            if not choices:
                return _unsat(self.backend, f"No valid transportation candidates for {spec.get('step_id')}.")
            transport_vars[index] = add_choice(f"transport_{index}", choices, "transportation")

        restaurant_vars = []
        for pos in data.meal_positions:
            choices = data.restaurants_for_day(pos[0])
            if not choices:
                return _unsat(self.backend, f"No restaurant candidates in {data.service_city(pos[0])}.")
            restaurant_vars.append((pos, add_choice(f"meal_{len(restaurant_vars)}", choices, pos[1]), choices))
        if enforce_diversity:
            for i, (_pos_i, var_i, choices_i) in enumerate(restaurant_vars):
                for _pos_j, var_j, choices_j in restaurant_vars[i + 1 :]:
                    _add_not_same_resource(opt, z3, var_i, choices_i, var_j, choices_j)
        for cuisine in data.required_cuisines:
            cuisine_key = cuisine.lower()
            cuisine_terms = [
                var == idx
                for _pos, var, choices in restaurant_vars
                for idx, candidate in enumerate(choices)
                if cuisine_key in str(candidate.get("attributes", {}).get("Cuisines", "")).lower()
            ]
            if not cuisine_terms:
                return _unsat(self.backend, f"No restaurant candidates satisfy required cuisine {cuisine}.")
            opt.add(z3.Or(cuisine_terms))

        attraction_vars = []
        for pos in data.attraction_positions:
            choices = data.attractions_for_day(pos[0])
            if not choices:
                return _unsat(self.backend, f"No attraction candidates in {data.service_city(pos[0])}.")
            attraction_vars.append((pos, add_choice(f"attraction_{len(attraction_vars)}", choices, "attractions"), choices))
        if enforce_diversity:
            for i, (_pos_i, var_i, choices_i) in enumerate(attraction_vars):
                for _pos_j, var_j, choices_j in attraction_vars[i + 1 :]:
                    _add_not_same_resource(opt, z3, var_i, choices_i, var_j, choices_j)

        accommodation_vars = []
        if data.nights > 0:
            for day_index in range(data.nights):
                choices = data.accommodations_for_day(day_index)
                if not choices:
                    return _unsat(self.backend, f"No accommodation candidates satisfy city, room, house-rule, and minimum-night constraints in {data.service_city(day_index)}.")
                accommodation_vars.append((day_index, add_choice(f"accommodation_{day_index}", choices, "accommodation"), choices))

        total_cost = sum(cost_terms, z3.RealVal(0))
        if data.budget is not None:
            opt.add(total_cost <= z3.RealVal(str(data.budget)))
        if opt.check() != z3.sat:
            return _unsat(
                self.backend,
                "No TravelPlanner assignment satisfies IR constraints.",
                [
                    {
                        "domain": "TravelPlanner",
                        "enforce_diversity": enforce_diversity,
                        "budget": data.budget,
                        "lower_bound": data.lower_bound(),
                        "message": "No assignment under current hard constraints.",
                    }
                ],
            )
        model = opt.model()
        steps = data.render(model, transport_vars, restaurant_vars, attraction_vars, accommodation_vars, selections)
        return {
            "status": "sat",
            "backend": self.backend,
            "violations": [],
            "steps": steps,
            "facts": {"current_cost": float(model.eval(total_cost).as_decimal(20).rstrip("?")) if hasattr(model.eval(total_cost), "as_decimal") else None, "people": data.people},
            "enforced_diversity": enforce_diversity,
        }


class _TravelProblem:
    def __init__(self, requirement: Requirement, ir: dict[str, Any], enforce_diversity: bool = True):
        self.requirement = requirement
        self.ir = ir
        self.people = int(_ir_constraint_value(ir, requirement, "people_number", ir_key="people", default=1) or 1)
        self.destination = str(_ir_constraint_value(ir, requirement, "destination", ir_key="destination", default="") or "")
        self.origin = str(_ir_constraint_value(ir, requirement, "origin", ir_key="origin", default="") or "")
        self.budget = _ir_constraint_value(ir, requirement, "budget")
        self.required_cuisines = [
            str(cuisine).strip()
            for cuisine in _ir_constraint_values(ir, requirement, "cuisine", constraints_key="required_cuisines")
            if str(cuisine).strip()
        ]
        self.transport_bans = {
            c.get("value")
            for c in _effective_constraints(ir, requirement)
            if c.get("type") == "transportation"
        }
        self.room_type = _canonical_room_type(_ir_constraint_value(ir, requirement, "room_type"))
        self.house_rule = _canonical_house_rule(_ir_constraint_value(ir, requirement, "house_rule"))
        self.steps = requirement.steps
        self.nights = max(0, len(self.steps) - 1)
        self.enforce_diversity = enforce_diversity
        self.route_legs = self._route_legs()
        self.transport_specs = [(leg["day_index"], self.steps[leg["day_index"]]) for leg in self.route_legs]
        self.day_service_cities = self._day_service_cities()
        self.meal_positions = self._meal_positions()
        self.attraction_positions = [(day_index, slot) for day_index in range(len(self.steps)) for slot in range(2)]
        self.restaurants_by_day = {
            day_index: self._limited_restaurants(self._by_type_city("restaurant", self.service_city(day_index)), day_index)
            for day_index in range(len(self.steps))
        }
        self.attractions_by_day = {
            day_index: self._limit_by_cost(self._by_type_city("attraction", self.service_city(day_index)), "attractions", 10)
            for day_index in range(len(self.steps))
        }
        self.accommodations_by_day = {
            day_index: self._limit_by_cost(
                [item for item in self._by_type_city("accommodation", self.service_city(day_index)) if self._accommodation_ok(item)],
                "accommodation",
                8,
            )
            for day_index in range(max(0, len(self.steps) - 1))
        }

    def validate(self) -> list[str]:
        out = []
        if not self.destination and not self.route_legs:
            out.append("Missing destination.")
        if self.steps and not self.day_service_cities:
            out.append("Could not infer TravelPlanner city route from transportation candidate sets.")
        if self.enforce_diversity:
            restaurant_counts = {}
            for pos in self.meal_positions:
                restaurant_counts[pos] = len(self.restaurants_for_day(pos[0]))
            if any(count == 0 for count in restaurant_counts.values()):
                out.append("Some itinerary days have no restaurant candidates in the inferred current city.")
            attraction_counts = {}
            for pos in self.attraction_positions:
                attraction_counts[pos] = len(self.attractions_for_day(pos[0]))
            if any(count == 0 for count in attraction_counts.values()):
                out.append("Some itinerary days have no attraction candidates in the inferred current city.")
        return out

    def _by_type_city(self, ctype: str, city: str | None) -> list[dict[str, Any]]:
        out = []
        for candidate_set in self.requirement.candidate_sets.values():
            if candidate_set.get("candidate_type") != ctype:
                continue
            if city and candidate_set.get("city") and _norm(candidate_set.get("city")) != _norm(city):
                continue
            out.extend(candidate_set.get("candidates", []))
        return out

    def _limited_restaurants(self, candidates: list[dict[str, Any]], day_index: int) -> list[dict[str, Any]]:
        need = sum(1 for pos in getattr(self, "meal_positions", []) if pos[0] == day_index) or 1
        chosen: list[dict[str, Any]] = []
        for cuisine in self.required_cuisines:
            matching = [item for item in candidates if cuisine.lower() in str(item.get("attributes", {}).get("Cuisines", "")).lower()]
            for item in sorted(matching, key=lambda c: self.cost(c, "restaurant"))[:2]:
                if item not in chosen:
                    chosen.append(item)
        for item in sorted(candidates, key=lambda c: self.cost(c, "restaurant")):
            if item not in chosen:
                chosen.append(item)
            if len(chosen) >= max(need, min(len(candidates), need + 8)):
                break
        return chosen

    def _meal_positions(self) -> list[tuple[int, str]]:
        positions: list[tuple[int, str]] = []
        if not self.steps:
            return positions
        leg_by_day = {leg["day_index"]: leg for leg in self.route_legs}
        for day_index in range(len(self.steps)):
            leg = leg_by_day.get(day_index)
            if leg and _norm(leg.get("from")) == _norm(self.origin):
                fields = ("dinner",)
            elif leg and _norm(leg.get("to")) == _norm(self.origin):
                fields = ("breakfast",)
            else:
                fields = ("breakfast", "lunch", "dinner")
            positions.extend((day_index, field) for field in fields)
        return positions

    def restaurants_for_day(self, day_index: int) -> list[dict[str, Any]]:
        return self.restaurants_by_day.get(day_index, [])

    def attractions_for_day(self, day_index: int) -> list[dict[str, Any]]:
        return self.attractions_by_day.get(day_index, [])

    def accommodations_for_day(self, day_index: int) -> list[dict[str, Any]]:
        return self.accommodations_by_day.get(day_index, [])

    def service_city(self, day_index: int) -> str | None:
        if 0 <= day_index < len(self.day_service_cities):
            return self.day_service_cities[day_index]
        return self.destination or None

    def _limit_by_cost(self, candidates: list[dict[str, Any]], field: str, limit: int) -> list[dict[str, Any]]:
        return sorted(candidates, key=lambda c: self.cost(c, field))[:limit]

    def lower_bound(self) -> float:
        total = 0.0
        for _index, spec in self.transport_specs:
            costs = [self.cost(candidate, "transportation") for candidate in self.transport_candidates(spec)]
            total += min(costs) if costs else 0.0
        for day_index, _field in self.meal_positions:
            restaurant_costs = sorted(self.cost(candidate, "restaurant") for candidate in self.restaurants_for_day(day_index))
            if restaurant_costs:
                total += restaurant_costs[0]
        for day_index in range(self.nights):
            accommodation_costs = sorted(self.cost(candidate, "accommodation") for candidate in self.accommodations_for_day(day_index))
            if accommodation_costs:
                total += accommodation_costs[0]
        return total

    def transport_candidates(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        leg = self._leg_for_day(self.steps.index(spec) if spec in self.steps else -1)
        if not leg:
            return []
        date = leg.get("date")
        expected_from = leg["from"]
        expected_to = leg["to"]
        out = []
        for key, candidate_set in self.requirement.candidate_sets.items():
            if candidate_set.get("candidate_type") != "transportation":
                continue
            if date and date not in key and not key.endswith(":ground"):
                continue
            if f"{expected_from}->{expected_to}" not in key:
                continue
            for candidate in candidate_set.get("candidates", []):
                mode = candidate.get("mode")
                attrs = candidate.get("attributes", {})
                if attrs.get("available") is False or attrs.get("raw") == "No valid information.":
                    continue
                if "no flight" in self.transport_bans and mode == "flight":
                    continue
                if "no self-driving" in self.transport_bans and mode == "self-driving":
                    continue
                if self.cost(candidate, "transportation") is None:
                    continue
                out.append(candidate)
        return out

    def _route_legs(self) -> list[dict[str, Any]]:
        legs = {}
        step_dates = {spec.get("date"): index for index, spec in enumerate(self.steps)}
        for key, candidate_set in self.requirement.candidate_sets.items():
            if candidate_set.get("candidate_type") != "transportation":
                continue
            parsed = _parse_transport_set_key(key)
            if not parsed:
                continue
            origin, destination, date = parsed
            if date == "ground":
                continue
            if date not in step_dates:
                continue
            legs[(step_dates[date], origin, destination, date)] = {
                "day_index": step_dates[date],
                "from": origin,
                "to": destination,
                "date": date,
            }
        if legs:
            return [legs[key] for key in sorted(legs)]
        return []

    def _day_service_cities(self) -> list[str]:
        if not self.steps:
            return []
        by_day = {leg["day_index"]: leg for leg in self.route_legs}
        current = self.origin or self.destination
        cities = []
        for day_index in range(len(self.steps)):
            leg = by_day.get(day_index)
            if leg:
                if _norm(leg["to"]) == _norm(self.origin):
                    cities.append(leg["from"])
                    current = leg["to"]
                else:
                    current = leg["to"]
                    cities.append(current)
            else:
                cities.append(current or self.destination)
        return cities

    def _leg_for_day(self, day_index: int) -> dict[str, Any] | None:
        for leg in self.route_legs:
            if leg["day_index"] == day_index:
                return leg
        return None

    def _accommodation_ok(self, candidate: dict[str, Any]) -> bool:
        attrs = candidate.get("attributes", {})
        if self.nights and float(attrs.get("minimum nights") or 1) > self.nights:
            return False
        if self.room_type and not _room_type_ok(candidate, str(self.room_type)):
            return False
        if self.house_rule and not _house_rule_ok(candidate, str(self.house_rule)):
            return False
        return True

    def cost(self, candidate: dict[str, Any], field: str) -> float:
        attrs = candidate.get("attributes", {})
        ctype = _candidate_type(self.requirement, candidate)
        if field == "transportation" or ctype == "transportation":
            return float(attrs.get("Price") or attrs.get("cost") or 0) * self.people
        if ctype == "restaurant":
            return float(attrs.get("Average Cost") or 0) * self.people
        if ctype == "accommodation":
            occupancy = float(attrs.get("maximum occupancy") or self.people or 1)
            return float(attrs.get("price") or 0) * math.ceil(self.people / occupancy)
        return 0.0

    def render(
        self,
        model: Any,
        transport_vars: dict[int, Any],
        restaurant_vars: list[tuple[tuple[int, str], Any, list[dict[str, Any]]]],
        attraction_vars: list[tuple[tuple[int, int], Any, list[dict[str, Any]]]],
        accommodation_vars: list[tuple[int, Any, list[dict[str, Any]]]],
        selections: dict[str, list[tuple[Any, dict[str, Any], str]]],
    ) -> list[dict[str, Any]]:
        meals: dict[tuple[int, str], dict[str, Any]] = {}
        for pos, var, choices in restaurant_vars:
            meals[pos] = choices[model.eval(var).as_long()]
        attractions: dict[int, list[dict[str, Any]]] = {idx: [] for idx in range(len(self.steps))}
        for (day_index, _slot), var, choices in attraction_vars:
            attractions[day_index].append(choices[model.eval(var).as_long()])
        accommodations = {
            day_index: choices[model.eval(var).as_long()]
            for day_index, var, choices in accommodation_vars
        }
        steps = []
        for day_index, spec in enumerate(self.steps):
            transport = None
            if day_index in transport_vars:
                choices = [candidate for _idx, candidate, _field in selections[f"transport_{day_index}"]]
                transport = choices[model.eval(transport_vars[day_index]).as_long()]
            steps.append(
                {
                    "step_id": spec.get("step_id"),
                    "current_city": self.service_city(day_index),
                    "transportation": _ref(transport),
                    "breakfast": _ref(meals.get((day_index, "breakfast"))),
                    "lunch": _ref(meals.get((day_index, "lunch"))),
                    "dinner": _ref(meals.get((day_index, "dinner"))),
                    "attractions": [_ref(item) for item in attractions.get(day_index, [])],
                    "accommodation": _ref(accommodations.get(day_index)) if day_index < len(self.steps) - 1 else None,
                }
            )
        return steps


def _hsc_ir_functions(ir: dict[str, Any]) -> dict[Any, str]:
    out = {}
    for stage in ir.get("workflow") or []:
        for step in stage.get("steps") or []:
            out[step.get("step_id")] = step.get("function")
    return out


def _hsc_candidates_for_spec(
    requirement: Requirement,
    spec: dict[str, Any],
    ir_function: str | None,
    catalog_path: Path,
    top_k: int | None,
) -> list[dict[str, Any]]:
    coarse = ir_function or str(spec.get("required_function") or "").split("/", 1)[0]
    catalog = _load_hsc_catalog(catalog_path)
    if catalog:
        candidates = list(catalog.get(coarse, []))
        return candidates[:top_k] if top_k is not None else candidates
    candidate_set = requirement.candidate_sets.get(spec.get("candidate_set_id") or spec.get("step_id"), {})
    candidates = [
        candidate
        for candidate in candidate_set.get("candidates", [])
        if str(candidate.get("function") or "").split("/", 1)[0] == coarse
    ]
    return candidates[:top_k] if top_k is not None else candidates


@lru_cache(maxsize=4)
def _load_hsc_catalog(path: Path) -> dict[str, list[dict[str, Any]]]:
    if not path.exists():
        return {}
    import json

    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    services = raw.get("services_by_function", raw)
    return {str(function): list(items) for function, items in services.items()}


def _hsc_score(ir: dict[str, Any], requirement: Requirement, candidate: dict[str, Any]) -> float:
    objective = ir.get("objective") or []
    if not objective:
        objective = [
            {"field": "normalized_downloads", "weight": 0.7, "direction": "maximize"},
            {"field": "reliabilities", "weight": 0.2, "direction": "maximize"},
            {"field": "successabilities", "weight": 0.1, "direction": "maximize"},
        ]
    attrs = candidate.get("attributes", {})
    score = 0.0
    for item in objective:
        value = float(attrs.get(item.get("field"), 0) or 0)
        weight = float(item.get("weight", 1) or 1)
        score += weight * (-value if item.get("direction") == "minimize" else value)
    return score


def _hsc_bound_violation(constraints: list[dict[str, Any]], choice_vars: list[tuple[dict[str, Any], Any, list[dict[str, Any]]]]) -> dict[str, Any] | None:
    if not choice_vars:
        return None
    for constraint in constraints:
        if constraint.get("scope") != "plan_average" or not constraint.get("field"):
            continue
        field = constraint["field"]
        mins = []
        maxs = []
        for _spec, _var, candidates in choice_vars:
            values = [float(candidate.get("attributes", {}).get(field, 0) or 0) for candidate in candidates]
            if not values:
                return None
            mins.append(min(values))
            maxs.append(max(values))
        lower = sum(mins) / len(mins)
        upper = sum(maxs) / len(maxs)
        value = float(constraint["value"])
        op = constraint.get("operator")
        if op in {">", ">="} and upper < value:
            return {
                "domain": "HSC",
                "constraint": constraint,
                "lower_bound": lower,
                "upper_bound": upper,
                "message": f"Plan-average {field} cannot reach {value}; maximum possible average is {upper:.4f}.",
            }
        if op in {"<", "<="} and lower > value:
            return {
                "domain": "HSC",
                "constraint": constraint,
                "lower_bound": lower,
                "upper_bound": upper,
                "message": f"Plan-average {field} cannot be below {value}; minimum possible average is {lower:.4f}.",
            }
    return None


def _hsc_relaxation_candidates(strict_result: dict[str, Any], hard_constraints: list[dict[str, Any]]) -> list[dict[str, Any]]:
    details = strict_result.get("violation_details") or []
    for detail in details:
        constraint = detail.get("constraint") if isinstance(detail, dict) else None
        if constraint in hard_constraints:
            return [constraint]
    if strict_result.get("reason") in {"constraint_unsat", "solver_unknown"}:
        return [constraint for constraint in hard_constraints if constraint.get("source") == "llm"] or list(hard_constraints)
    return []


def _hsc_step(spec: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "step_id": spec.get("step_id"),
        "selected_resource_id": candidate.get("resource_id"),
        "selected_resource_name": candidate.get("name"),
        "function": candidate.get("function") or spec.get("required_function"),
    }


def _add_compare(solver: Any, left: Any, op: str, right: Any) -> None:
    if op == ">":
        solver.add(left > right)
    elif op == ">=":
        solver.add(left >= right)
    elif op == "<":
        solver.add(left < right)
    elif op == "<=":
        solver.add(left <= right)
    elif op in {"=", "=="}:
        solver.add(left == right)


def _with_elapsed(result: dict[str, Any], started: float) -> dict[str, Any]:
    result.setdefault("timing", {})["solver_seconds"] = round(time.perf_counter() - started, 6)
    return result


def _add_not_same_resource(solver: Any, z3: Any, left_var: Any, left_candidates: list[dict[str, Any]], right_var: Any, right_candidates: list[dict[str, Any]]) -> None:
    for left_idx, left in enumerate(left_candidates):
        for right_idx, right in enumerate(right_candidates):
            if str(left.get("resource_id")) == str(right.get("resource_id")):
                solver.add(z3.Not(z3.And(left_var == left_idx, right_var == right_idx)))


def _parse_transport_set_key(key: str) -> tuple[str, str, str] | None:
    if not key.startswith("transportation:") or "->" not in key:
        return None
    route_date = key.removeprefix("transportation:")
    route, _, date = route_date.rpartition(":")
    origin, sep, destination = route.partition("->")
    if not sep or not origin or not destination or not date:
        return None
    return origin, destination, date


def _constraint_value(requirement: Requirement, ctype: str) -> Any:
    for constraint in list(requirement.hard_constraints) + list(requirement.commonsense_constraints):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    return None


def _effective_constraints(ir: dict[str, Any], requirement: Requirement) -> list[dict[str, Any]]:
    hard = ir.get("hard_constraints")
    commonsense = ir.get("commonsense_constraints")
    if hard is not None or commonsense is not None:
        return list(hard or []) + list(commonsense or [])
    return list(requirement.hard_constraints) + list(requirement.commonsense_constraints)


def _ir_constraint_value(
    ir: dict[str, Any],
    requirement: Requirement,
    ctype: str,
    *,
    ir_key: str | None = None,
    constraints_key: str | None = None,
    default: Any = None,
) -> Any:
    for constraint in _effective_constraints(ir, requirement):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    constraints = ir.get("constraints") or {}
    key = constraints_key or ctype
    if key in constraints and constraints.get(key) not in (None, ""):
        return constraints.get(key)
    if ir_key and ir.get(ir_key) not in (None, "", []):
        return ir.get(ir_key)
    if ir.get("constraint_source") == "llm":
        return default
    return _constraint_value(requirement, ctype) if default is None else (_constraint_value(requirement, ctype) or default)


def _ir_constraint_values(ir: dict[str, Any], requirement: Requirement, ctype: str, *, constraints_key: str | None = None) -> list[Any]:
    values: list[Any] = []
    for constraint in _effective_constraints(ir, requirement):
        if constraint.get("type") == ctype:
            values.extend(_as_list(constraint.get("value")))
    if values:
        return values
    constraints = ir.get("constraints") or {}
    key = constraints_key or ctype
    if key in constraints and constraints.get(key) not in (None, ""):
        return _as_list(constraints.get(key))
    if ir.get("constraint_source") == "llm":
        return []
    return _as_list(_constraint_value(requirement, ctype))


def _as_list(value: Any) -> list[Any]:
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return [item for item in value if item not in (None, "")]
    return [value]


def _candidate_type(requirement: Requirement, candidate: dict[str, Any]) -> str | None:
    rid = str(candidate.get("resource_id"))
    for candidate_set in requirement.candidate_sets.values():
        for item in candidate_set.get("candidates", []):
            if str(item.get("resource_id")) == rid:
                return candidate_set.get("candidate_type")
    return None


def _room_type_ok(candidate: dict[str, Any], rule: str | None) -> bool:
    rule = _canonical_room_type(rule)
    if not rule:
        return True
    room_type = candidate.get("attributes", {}).get("room type")
    expected = {"shared room": "Shared room", "private room": "Private room", "entire room": "Entire home/apt"}
    if rule == "not shared room":
        return room_type != "Shared room"
    return room_type == expected.get(rule, room_type)


def _house_rule_ok(candidate: dict[str, Any], rule: str | None) -> bool:
    rule = _canonical_house_rule(rule)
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
    text = _norm(value)
    if not text:
        return None
    if "not" in text and "shared" in text:
        return "not shared room"
    if "private" in text:
        return "private room"
    if "shared" in text:
        return "shared room"
    if "entire" in text or "whole" in text:
        return "entire room"
    return text


def _canonical_house_rule(value: Any) -> str | None:
    text = _norm(value)
    if not text:
        return None
    mapping = [
        ("children under 10", ("children under 10", "child under 10", "kids under 10")),
        ("smoking", ("smoking", "smoke")),
        ("parties", ("parties", "party")),
        ("visitors", ("visitors", "visitor")),
        ("pets", ("pets", "pet")),
    ]
    for canonical, aliases in mapping:
        if any(alias in text for alias in aliases):
            return canonical
    return text


def _ref(candidate: dict[str, Any] | None) -> dict[str, Any] | None:
    if not candidate:
        return None
    return {"resource_id": candidate.get("resource_id"), "name": candidate.get("name")}


def _norm(value: Any) -> str:
    return str(value or "").strip().lower()


def _unsat(backend: str, message: str, details: list[dict[str, Any]] | None = None, reason: str | None = None) -> dict[str, Any]:
    result = {
        "status": "unsat",
        "backend": backend,
        "violations": [message],
        "violation_details": details or [{"message": message}],
        "steps": [],
    }
    if reason:
        result["reason"] = reason
    return result
