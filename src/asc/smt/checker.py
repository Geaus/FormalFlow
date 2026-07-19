from __future__ import annotations

import itertools
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from asc.schemas import Requirement


class ConstraintChecker:
    """Domain constraint checker with SMT-style satisfiability feedback.

    If z3-solver is installed, HSC average QoS constraints are encoded as z3
    formulas over selected and remaining service choices. TravelPlanner uses
    grounded resource facts and numeric constraints; its feedback is still
    phrased as satisfiability over the partial plan.
    """

    def __init__(self) -> None:
        try:
            import z3  # type: ignore
        except ModuleNotFoundError:
            z3 = None
        self.z3 = z3

    def rejected(self, violations: list[str], details: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return {
            "status": "unsat",
            "backend": self.backend,
            "violations": violations,
            "violation_details": details or [{"message": item} for item in violations],
            "suggestions": _suggestions(details or [{"message": item} for item in violations], violations),
        }

    @property
    def backend(self) -> str:
        return "z3" if self.z3 is not None else "python-fallback"

    def check_partial(self, requirement: Requirement, steps: list[dict[str, Any]]) -> dict[str, Any]:
        if requirement.dataset.lower() == "hsc":
            return self._check_hsc(requirement, steps, partial=True)
        if requirement.dataset.lower() == "travelplanner":
            return self._check_travel(requirement, steps, partial=True)
        return self.rejected([f"Unsupported dataset: {requirement.dataset}"])

    def check_final(self, requirement: Requirement, steps: list[dict[str, Any]]) -> dict[str, Any]:
        if len(steps) != len(requirement.steps):
            return self.rejected([f"Expected {len(requirement.steps)} steps, got {len(steps)}."])
        if requirement.dataset.lower() == "hsc":
            return self._check_hsc(requirement, steps, partial=False)
        if requirement.dataset.lower() == "travelplanner":
            return self._check_travel(requirement, steps, partial=False)
        return self.rejected([f"Unsupported dataset: {requirement.dataset}"])

    def _check_hsc(self, requirement: Requirement, steps: list[dict[str, Any]], partial: bool) -> dict[str, Any]:
        grounding_details = self._validate_hsc_grounding_details(requirement, steps)
        if grounding_details:
            return self.rejected([item["message"] for item in grounding_details], grounding_details)
        if self.z3 is not None:
            return self._check_hsc_z3(requirement, steps, partial)
        return self._check_hsc_bounds(requirement, steps, partial)

    def _check_hsc_z3(self, requirement: Requirement, steps: list[dict[str, Any]], partial: bool) -> dict[str, Any]:
        z3 = self.z3
        solver = z3.Solver()
        step_by_id = {step["step_id"]: step for step in steps}
        expr_by_field: dict[str, Any] = {}
        n = len(requirement.steps)
        selected_details = []

        for spec in requirement.steps:
            set_id = spec["candidate_set_id"]
            candidates = requirement.candidate_sets[set_id]["candidates"]
            fixed = step_by_id.get(spec["step_id"])
            if fixed:
                candidate = _hsc_selected_candidate(requirement, spec, fixed)
                if not candidate:
                    return self.rejected([f"{fixed.get('selected_resource_id')} is not grounded in HSC service catalog."])
                selected_details.append({"step_id": spec["step_id"], "resource_id": candidate["resource_id"]})
                for field, value in candidate.get("attributes", {}).items():
                    if isinstance(value, (int, float)):
                        expr_by_field[field] = expr_by_field.get(field, z3.RealVal(0)) + z3.RealVal(str(value))
            elif partial:
                var = z3.Int(f"choice_{spec['step_id']}")
                solver.add(var >= 0, var < len(candidates))
                for field in _numeric_fields(candidates):
                    expr = z3.RealVal(0)
                    for idx, candidate in enumerate(candidates):
                        value = candidate.get("attributes", {}).get(field, 0)
                        expr = expr + z3.If(var == idx, z3.RealVal(str(value)), z3.RealVal(0))
                    expr_by_field[field] = expr_by_field.get(field, z3.RealVal(0)) + expr

        for constraint in requirement.hard_constraints:
            if constraint.get("scope") != "plan_average":
                continue
            field = constraint["field"]
            avg = expr_by_field.get(field, z3.RealVal(0)) / n
            value = z3.RealVal(str(constraint["value"]))
            op = constraint["operator"]
            if op == ">":
                solver.add(avg > value)
            elif op == ">=":
                solver.add(avg >= value)
            elif op == "<":
                solver.add(avg < value)
            elif op == "<=":
                solver.add(avg <= value)
            elif op in {"=", "=="}:
                solver.add(avg == value)

        status = solver.check()
        if status == z3.sat:
            return {
                "status": "sat",
                "backend": self.backend,
                "violations": [],
                "selected": selected_details,
                "metrics": _hsc_metric_summary(requirement, steps, partial),
            }
        details = _hsc_violation_details(requirement, steps, partial)
        messages = [item["message"] for item in details]
        return self.rejected(messages, details)

    def _check_hsc_bounds(self, requirement: Requirement, steps: list[dict[str, Any]], partial: bool) -> dict[str, Any]:
        step_by_id = {step["step_id"]: step for step in steps}
        n = len(requirement.steps)
        violations = []
        for constraint in requirement.hard_constraints:
            field = constraint.get("field")
            if constraint.get("scope") != "plan_average" or not field:
                continue
            total = 0.0
            remaining_values: list[list[float]] = []
            for spec in requirement.steps:
                candidates = requirement.candidate_sets[spec["candidate_set_id"]]["candidates"]
                fixed = step_by_id.get(spec["step_id"])
                if fixed:
                    candidate = _hsc_selected_candidate(requirement, spec, fixed)
                    if not candidate:
                        violations.append(f"{fixed.get('selected_resource_id')} is not grounded in HSC service catalog.")
                        continue
                    total += float(candidate.get("attributes", {}).get(field, 0))
                elif partial:
                    remaining_values.append([float(c.get("attributes", {}).get(field, 0)) for c in candidates])
            possible = _compare_possible(total, remaining_values, n, constraint["operator"], float(constraint["value"]))
            if not possible:
                violations.append(f"HSC average {field} cannot satisfy {constraint['operator']} {constraint['value']}.")
        details = _hsc_violation_details(requirement, steps, partial) if violations else []
        return self.rejected(violations, details) if violations else {
            "status": "sat",
            "backend": self.backend,
            "violations": [],
            "metrics": _hsc_metric_summary(requirement, steps, partial),
        }

    def _validate_hsc_grounding(self, requirement: Requirement, steps: list[dict[str, Any]]) -> list[str]:
        return [item["message"] for item in self._validate_hsc_grounding_details(requirement, steps)]

    def _validate_hsc_grounding_details(self, requirement: Requirement, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        violations = []
        expected = requirement.steps[: len(steps)]
        for spec, step in zip(expected, steps):
            candidates = requirement.candidate_sets[spec["candidate_set_id"]]["candidates"]
            if step.get("step_id") != spec.get("step_id"):
                violations.append(
                    {
                        "domain": "HSC",
                        "message": f"Expected step_id {spec.get('step_id')}, got {step.get('step_id')}.",
                        "expected_step_id": spec.get("step_id"),
                        "actual_step_id": step.get("step_id"),
                        "candidate_set_id": spec["candidate_set_id"],
                        "allowed_resource_ids": [item.get("resource_id") for item in candidates],
                    }
                )
                continue
            candidate = _candidate_by_id(candidates, step.get("selected_resource_id"))
            if not candidate:
                catalog_candidate = _hsc_catalog_candidate(step.get("selected_resource_id"))
                if catalog_candidate and _coarse(catalog_candidate.get("function")) == _coarse(step.get("function")):
                    continue
                violations.append(
                    {
                        "domain": "HSC",
                        "message": f"{step.get('selected_resource_id')} is not grounded in HSC service catalog.",
                        "step_id": spec.get("step_id"),
                        "candidate_set_id": spec["candidate_set_id"],
                        "actual_resource_id": step.get("selected_resource_id"),
                    }
                )
            elif candidate.get("function") != spec.get("required_function"):
                if _coarse(candidate.get("function")) != _coarse(step.get("function")):
                    violations.append(
                        {
                            "domain": "HSC",
                            "message": f"{step.get('step_id')} selected function does not match selected coarse function.",
                            "step_id": spec.get("step_id"),
                            "actual_function": candidate.get("function"),
                            "selected_function": step.get("function"),
                            "resource_id": candidate.get("resource_id"),
                        }
                    )
        return violations

    def _check_travel(self, requirement: Requirement, steps: list[dict[str, Any]], partial: bool) -> dict[str, Any]:
        violations = self._validate_travel_grounding(requirement, steps)
        facts = _TravelFacts(requirement, steps)
        detail_items = facts.constraint_violation_details(partial)
        violations.extend(item["message"] for item in detail_items)
        return self.rejected(violations, detail_items) if violations else {
            "status": "sat",
            "backend": self.backend,
            "violations": [],
            "facts": facts.summary(),
        }

    def _validate_travel_grounding(self, requirement: Requirement, steps: list[dict[str, Any]]) -> list[str]:
        violations = []
        expected = requirement.steps[: len(steps)]
        resource_index = _resource_index(requirement)
        for spec, step in zip(expected, steps):
            if step.get("step_id") != spec.get("step_id"):
                violations.append(f"Expected step_id {spec.get('step_id')}, got {step.get('step_id')}.")
            for field in ("transportation", "breakfast", "lunch", "dinner", "accommodation"):
                ref = step.get(field)
                if ref in (None, "-", ""):
                    continue
                rid = _resource_id(ref)
                if rid not in resource_index:
                    violations.append(f"{field} resource_id {rid} is not grounded in candidate_sets.")
            for ref in step.get("attractions") or []:
                rid = _resource_id(ref)
                if rid not in resource_index:
                    violations.append(f"attraction resource_id {rid} is not grounded in candidate_sets.")
        return violations


class _TravelFacts:
    def __init__(self, requirement: Requirement, steps: list[dict[str, Any]]):
        self.requirement = requirement
        self.steps = steps
        self.index = _resource_index(requirement)
        self.people = int(_constraint_value(requirement, "people_number") or 1)

    def constraint_violation_details(self, partial: bool) -> list[dict[str, Any]]:
        violations: list[dict[str, Any]] = []
        for constraint in _all_constraints(self.requirement):
            ctype = constraint.get("type")
            if ctype == "budget":
                cost = self.total_cost()
                remaining_min_cost = self.remaining_min_cost() if partial else 0.0
                projected_cost = cost + remaining_min_cost
                budget = float(constraint["value"])
                if projected_cost > budget:
                    violations.append(
                        {
                            "domain": "TravelPlanner",
                            "constraint": constraint,
                            "message": (
                                f"Projected grounded cost {projected_cost:.2f} exceeds budget {constraint['value']} "
                                f"(current {cost:.2f}, minimum remaining {remaining_min_cost:.2f})."
                            ),
                            "current_value": cost,
                            "target_value": constraint["value"],
                            "remaining_min_cost": remaining_min_cost,
                            "projected_value": projected_cost,
                            "excess": projected_cost - budget,
                            "offending_steps": self.cost_breakdown(),
                        }
                    )
            elif ctype == "days" and not partial and len(self.steps) != int(constraint["value"]):
                violations.append({"constraint": constraint, "message": f"Expected {constraint['value']} days, got {len(self.steps)}."})
            elif ctype == "date_range" and not partial:
                expected = list(constraint["value"])
                got = [spec.get("date") for spec in self.requirement.steps[: len(self.steps)]]
                if got != expected:
                    violations.append({"constraint": constraint, "message": "Date range does not match task_structure dates.", "current_value": got})
            elif ctype == "transportation":
                violations.extend(self._transport_violations(str(constraint.get("value")), constraint))
            elif ctype == "room_type":
                violations.extend(self._room_type_violations(str(constraint.get("value")), constraint))
            elif ctype == "house_rule":
                violations.extend(self._house_rule_violations(str(constraint.get("value")), constraint))
            elif ctype == "cuisine" and not partial:
                missing = self._missing_cuisines(list(constraint.get("value") or []))
                if missing:
                    violations.append(
                        {
                            "constraint": constraint,
                            "message": f"Missing required cuisines: {', '.join(missing)}.",
                            "missing_values": missing,
                            "selected_meals": self.meal_breakdown(),
                        }
                    )
        return violations

    def total_cost(self) -> float:
        total = 0.0
        for step in self.steps:
            for field in ("transportation", "breakfast", "lunch", "dinner", "accommodation"):
                candidate = self._candidate(step.get(field))
                if not candidate:
                    continue
                attrs = candidate.get("attributes", {})
                ctype = self.index[_key(candidate)]["candidate_type"]
                if ctype == "transportation":
                    total += float(attrs.get("Price") or attrs.get("cost") or 0) * self.people
                elif ctype == "restaurant":
                    total += float(attrs.get("Average Cost") or 0) * self.people
                elif ctype == "accommodation":
                    occupancy = float(attrs.get("maximum occupancy") or self.people or 1)
                    total += float(attrs.get("price") or 0) * math.ceil(self.people / occupancy)
        return total

    def cost_breakdown(self) -> list[dict[str, Any]]:
        rows = []
        for step in self.steps:
            for field in ("transportation", "breakfast", "lunch", "dinner", "accommodation"):
                candidate = self._candidate(step.get(field))
                if not candidate:
                    continue
                attrs = candidate.get("attributes", {})
                ctype = self.index[_key(candidate)]["candidate_type"]
                if ctype == "transportation":
                    unit = float(attrs.get("Price") or attrs.get("cost") or 0)
                    amount = unit * self.people
                    metric = "Price/cost"
                elif ctype == "restaurant":
                    unit = float(attrs.get("Average Cost") or 0)
                    amount = unit * self.people
                    metric = "Average Cost"
                elif ctype == "accommodation":
                    occupancy = float(attrs.get("maximum occupancy") or self.people or 1)
                    unit = float(attrs.get("price") or 0)
                    amount = unit * math.ceil(self.people / occupancy)
                    metric = "price"
                else:
                    continue
                rows.append(
                    {
                        "step_id": step.get("step_id"),
                        "field": field,
                        "resource_id": candidate.get("resource_id"),
                        "resource_name": candidate.get("name"),
                        "candidate_type": ctype,
                        "metric": metric,
                        "metric_value": unit,
                        "cost_contribution": amount,
                    }
                )
        return sorted(rows, key=lambda item: item["cost_contribution"], reverse=True)

    def remaining_min_cost(self) -> float:
        total = 0.0
        for index, spec in enumerate(self.requirement.steps[len(self.steps) :], start=len(self.steps)):
            total += self._min_transport_cost(spec)
            total += self._min_meal_cost() * 3
            if index < len(self.requirement.steps) - 1:
                total += self._min_accommodation_cost()
        return total

    def _min_transport_cost(self, spec: dict[str, Any]) -> float:
        costs = []
        blocked = {constraint.get("value") for constraint in _all_constraints(self.requirement) if constraint.get("type") == "transportation"}
        date = spec.get("date")
        for key, candidate_set in self.requirement.candidate_sets.items():
            if candidate_set.get("candidate_type") != "transportation":
                continue
            if date and date not in key and not key.endswith(":ground"):
                continue
            for candidate in candidate_set.get("candidates", []):
                if candidate.get("attributes", {}).get("available") is False:
                    continue
                mode = candidate.get("mode")
                if "no flight" in blocked and mode == "flight":
                    continue
                if "no self-driving" in blocked and mode == "self-driving":
                    continue
                attrs = candidate.get("attributes", {})
                costs.append(float(attrs.get("Price") or attrs.get("cost") or 0) * self.people)
        return min(costs) if costs else 0.0

    def _min_meal_cost(self) -> float:
        costs = []
        for candidate_set in self.requirement.candidate_sets.values():
            if candidate_set.get("candidate_type") != "restaurant":
                continue
            for candidate in candidate_set.get("candidates", []):
                costs.append(float(candidate.get("attributes", {}).get("Average Cost") or 0) * self.people)
        return min(costs) if costs else 0.0

    def _min_accommodation_cost(self) -> float:
        costs = []
        room_rule = _constraint_value(self.requirement, "room_type")
        house_rule = _constraint_value(self.requirement, "house_rule")
        for candidate_set in self.requirement.candidate_sets.values():
            if candidate_set.get("candidate_type") != "accommodation":
                continue
            for candidate in candidate_set.get("candidates", []):
                if not _room_type_ok(candidate, room_rule) or not _house_rule_ok(candidate, house_rule):
                    continue
                attrs = candidate.get("attributes", {})
                occupancy = float(attrs.get("maximum occupancy") or self.people or 1)
                costs.append(float(attrs.get("price") or 0) * math.ceil(self.people / occupancy))
        return min(costs) if costs else 0.0

    def meal_breakdown(self) -> list[dict[str, Any]]:
        rows = []
        for step in self.steps:
            for field in ("breakfast", "lunch", "dinner"):
                candidate = self._candidate(step.get(field))
                if not candidate:
                    continue
                rows.append(
                    {
                        "step_id": step.get("step_id"),
                        "field": field,
                        "resource_id": candidate.get("resource_id"),
                        "resource_name": candidate.get("name"),
                        "cuisines": candidate.get("attributes", {}).get("Cuisines"),
                    }
                )
        return rows

    def diversity_violation_details(self, partial: bool) -> list[dict[str, Any]]:
        violations = []
        violations.extend(self._duplicate_refs("diverse_restaurants", ("breakfast", "lunch", "dinner")))
        violations.extend(self._duplicate_attractions())
        return violations

    def _duplicate_refs(self, constraint_type: str, fields: tuple[str, ...]) -> list[dict[str, Any]]:
        seen: dict[Any, dict[str, Any]] = {}
        violations = []
        for step in self.steps:
            for field in fields:
                rid = _resource_id(step.get(field))
                if rid is None:
                    continue
                if rid in seen:
                    candidate = self._candidate(step.get(field))
                    first = seen[rid]
                    violations.append(
                        {
                            "domain": "TravelPlanner",
                            "constraint": {"type": constraint_type, "operator": "no_repeat"},
                            "message": f"{step.get('step_id')} {field} repeats resource {rid} already used in {first.get('step_id')} {first.get('field')}.",
                            "step_id": step.get("step_id"),
                            "field": field,
                            "resource_id": rid,
                            "resource_name": (candidate or {}).get("name"),
                            "first_use": first,
                        }
                    )
                else:
                    seen[rid] = {"step_id": step.get("step_id"), "field": field}
        return violations

    def _duplicate_attractions(self) -> list[dict[str, Any]]:
        seen: dict[Any, dict[str, Any]] = {}
        violations = []
        for step in self.steps:
            for index, ref in enumerate(step.get("attractions") or []):
                rid = _resource_id(ref)
                if rid is None:
                    continue
                if rid in seen:
                    candidate = self._candidate(ref)
                    first = seen[rid]
                    violations.append(
                        {
                            "domain": "TravelPlanner",
                            "constraint": {"type": "diverse_attractions", "operator": "no_repeat"},
                            "message": f"{step.get('step_id')} attraction repeats resource {rid} already used in {first.get('step_id')}.",
                            "step_id": step.get("step_id"),
                            "field": "attractions",
                            "resource_id": rid,
                            "resource_name": (candidate or {}).get("name"),
                            "first_use": first,
                            "attraction_index": index,
                        }
                    )
                else:
                    seen[rid] = {"step_id": step.get("step_id"), "field": "attractions", "attraction_index": index}
        return violations

    def summary(self) -> dict[str, Any]:
        return {"current_cost": self.total_cost(), "people": self.people}

    def _candidate(self, ref: Any) -> dict[str, Any] | None:
        rid = _resource_id(ref)
        if rid is None:
            return None
        item = self.index.get(rid)
        return item["candidate"] if item else None

    def _transport_violations(self, rule: str, constraint: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        for step in self.steps:
            candidate = self._candidate(step.get("transportation"))
            mode = (candidate or {}).get("mode")
            if rule == "no flight" and mode == "flight":
                out.append(_travel_detail(constraint, step, "transportation", candidate, "mode", mode, "no flight"))
            if rule == "no self-driving" and mode == "self-driving":
                out.append(_travel_detail(constraint, step, "transportation", candidate, "mode", mode, "no self-driving"))
        return out

    def _room_type_violations(self, rule: str, constraint: dict[str, Any]) -> list[dict[str, Any]]:
        expected = {
            "shared room": "Shared room",
            "private room": "Private room",
            "entire room": "Entire home/apt",
        }
        out = []
        for step in self.steps:
            candidate = self._candidate(step.get("accommodation"))
            room_type = (candidate or {}).get("attributes", {}).get("room type")
            if not room_type:
                continue
            if rule == "not shared room" and room_type == "Shared room":
                out.append(_travel_detail(constraint, step, "accommodation", candidate, "room type", room_type, rule))
            elif rule in expected and room_type != expected[rule]:
                out.append(_travel_detail(constraint, step, "accommodation", candidate, "room type", room_type, rule))
        return out

    def _house_rule_violations(self, rule: str, constraint: dict[str, Any]) -> list[dict[str, Any]]:
        forbidden = {
            "smoking": "No smoking",
            "parties": "No parties",
            "children under 10": "No children under 10",
            "visitors": "No visitors",
            "pets": "No pets",
        }.get(rule)
        if not forbidden:
            return []
        out = []
        for step in self.steps:
            candidate = self._candidate(step.get("accommodation"))
            house_rules = str((candidate or {}).get("attributes", {}).get("house_rules", ""))
            if forbidden in house_rules:
                out.append(_travel_detail(constraint, step, "accommodation", candidate, "house_rules", house_rules, f"must allow {rule}"))
        return out

    def _missing_cuisines(self, required: list[str]) -> list[str]:
        seen = set()
        for step in self.steps:
            for field in ("breakfast", "lunch", "dinner"):
                candidate = self._candidate(step.get(field))
                cuisines = str((candidate or {}).get("attributes", {}).get("Cuisines", ""))
                for cuisine in required:
                    if cuisine in cuisines:
                        seen.add(cuisine)
        return [cuisine for cuisine in required if cuisine not in seen]


def _numeric_fields(candidates: list[dict[str, Any]]) -> set[str]:
    fields = set()
    for candidate in candidates:
        for key, value in candidate.get("attributes", {}).items():
            if isinstance(value, (int, float)):
                fields.add(key)
    return fields


def _hsc_metric_summary(requirement: Requirement, steps: list[dict[str, Any]], partial: bool) -> dict[str, Any]:
    step_by_id = {step.get("step_id"): step for step in steps}
    summaries = {}
    n = len(requirement.steps)
    for constraint in requirement.hard_constraints:
        if constraint.get("scope") != "plan_average":
            continue
        field = constraint.get("field")
        if not field:
            continue
        selected = []
        total = 0.0
        remaining_ranges = []
        for spec in requirement.steps:
            candidates = requirement.candidate_sets[spec["candidate_set_id"]]["candidates"]
            fixed = step_by_id.get(spec["step_id"])
            if fixed:
                candidate = _hsc_selected_candidate(requirement, spec, fixed)
                if not candidate:
                    continue
                value = float(candidate.get("attributes", {}).get(field, 0))
                total += value
                selected.append(
                    {
                        "step_id": spec["step_id"],
                        "candidate_set_id": spec["candidate_set_id"],
                        "resource_id": candidate.get("resource_id"),
                        "resource_name": candidate.get("name"),
                        "attribute": field,
                        "value": value,
                    }
                )
            elif partial:
                values = [float(candidate.get("attributes", {}).get(field, 0)) for candidate in candidates]
                remaining_ranges.append(
                    {
                        "step_id": spec["step_id"],
                        "candidate_set_id": spec["candidate_set_id"],
                        "min": min(values) if values else 0,
                        "max": max(values) if values else 0,
                    }
                )
        min_possible = total + sum(item["min"] for item in remaining_ranges)
        max_possible = total + sum(item["max"] for item in remaining_ranges)
        summaries[field] = {
            "constraint": constraint,
            "selected_average": total / n,
            "best_possible_average": (max_possible if constraint.get("operator") in {">", ">="} else min_possible) / n,
            "possible_average_range": [min_possible / n, max_possible / n],
            "selected": selected,
            "remaining_ranges": remaining_ranges,
        }
    return summaries


def _hsc_violation_details(requirement: Requirement, steps: list[dict[str, Any]], partial: bool) -> list[dict[str, Any]]:
    summaries = _hsc_metric_summary(requirement, steps, partial)
    details = []
    for field, summary in summaries.items():
        constraint = summary["constraint"]
        op = constraint["operator"]
        target = float(constraint["value"])
        possible = _compare(float(summary["best_possible_average"]), op, target)
        if possible:
            continue
        selected = summary["selected"]
        if op in {">", ">="}:
            offenders = sorted(selected, key=lambda item: item["value"])[:5]
            direction = "too low"
        else:
            offenders = sorted(selected, key=lambda item: item["value"], reverse=True)[:5]
            direction = "too high"
        details.append(
            {
                "domain": "HSC",
                "constraint": constraint,
                "field": field,
                "message": (
                    f"No completion can satisfy HSC average {field} {op} {target}; "
                    f"best possible average is {summary['best_possible_average']:.6f}."
                ),
                "current_selected_average": summary["selected_average"],
                "best_possible_average": summary["best_possible_average"],
                "possible_average_range": summary["possible_average_range"],
                "offending_selected_resources": offenders,
                "diagnosis": f"Selected resources have {field} values that are {direction} for this constraint.",
            }
        )
    if not details:
        constraints = [
            f"{item.get('field')} {item.get('operator')} {item.get('value')}"
            for item in requirement.hard_constraints
            if item.get("scope") == "plan_average"
        ]
        details.append({"domain": "HSC", "message": f"No completion can satisfy HSC {', '.join(constraints)} from this partial plan."})
    return details


def _travel_detail(
    constraint: dict[str, Any],
    step: dict[str, Any],
    field: str,
    candidate: dict[str, Any] | None,
    metric: str,
    actual: Any,
    expected: Any,
) -> dict[str, Any]:
    rid = (candidate or {}).get("resource_id")
    name = (candidate or {}).get("name")
    return {
        "domain": "TravelPlanner",
        "constraint": constraint,
        "message": f"{step.get('step_id')} {field} resource {rid} violates {constraint.get('type')}={constraint.get('value')}.",
        "step_id": step.get("step_id"),
        "field": field,
        "resource_id": rid,
        "resource_name": name,
        "metric": metric,
        "actual_value": actual,
        "expected": expected,
    }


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


def _suggestions(details: list[dict[str, Any]], fallback: list[str]) -> list[str]:
    suggestions = []
    for detail in details:
        domain = detail.get("domain")
        if domain == "HSC":
            field = detail.get("field")
            offenders = detail.get("offending_selected_resources") or []
            if offenders and field:
                steps = ", ".join(str(item.get("step_id")) for item in offenders)
                suggestions.append(f"Reconsider selected resources for {steps}; choose candidates with better {field}.")
            elif field:
                suggestions.append(f"Choose remaining candidates that improve {field}; current partial plan may be impossible.")
        elif domain == "TravelPlanner":
            ctype = (detail.get("constraint") or {}).get("type")
            if ctype == "budget":
                expensive = detail.get("offending_steps") or []
                if expensive:
                    top = expensive[0]
                    suggestions.append(
                        f"Reduce cost by replacing {top.get('step_id')} {top.get('field')} "
                        f"{top.get('resource_id')} ({top.get('cost_contribution')})."
                    )
            elif detail.get("field"):
                suggestions.append(
                    f"Replace {detail.get('step_id')} {detail.get('field')} resource {detail.get('resource_id')} "
                    f"to satisfy {ctype}={detail.get('constraint', {}).get('value')}."
                )
    return suggestions or fallback


def _candidate_by_id(candidates: list[dict[str, Any]], resource_id: Any) -> dict[str, Any] | None:
    for candidate in candidates:
        if str(candidate.get("resource_id")) == str(resource_id):
            return candidate
    return None


def _hsc_selected_candidate(requirement: Requirement, spec: dict[str, Any], step: dict[str, Any]) -> dict[str, Any] | None:
    candidates = requirement.candidate_sets[spec["candidate_set_id"]]["candidates"]
    candidate = _candidate_by_id(candidates, step.get("selected_resource_id"))
    if candidate:
        return candidate
    catalog_candidate = _hsc_catalog_candidate(step.get("selected_resource_id"))
    if catalog_candidate and _coarse(catalog_candidate.get("function")) == _coarse(step.get("function")):
        return catalog_candidate
    return None


@lru_cache(maxsize=1)
def _hsc_catalog_index() -> dict[str, dict[str, Any]]:
    path = Path("dataset/HSC/service_catalog.json")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    index = {}
    for items in raw.get("services_by_function", {}).values():
        if not isinstance(items, list):
            continue
        for item in items:
            index[str(item.get("resource_id"))] = item
    return index


def _hsc_catalog_candidate(resource_id: Any) -> dict[str, Any] | None:
    return _hsc_catalog_index().get(str(resource_id))


def _coarse(function: Any) -> str:
    return str(function or "").split("/", 1)[0]


def _compare_possible(total: float, remaining_values: list[list[float]], n: int, op: str, target: float) -> bool:
    if not remaining_values:
        return _compare(total / n, op, target)
    if op in {">", ">="}:
        best = total + sum(max(values) for values in remaining_values)
    elif op in {"<", "<="}:
        best = total + sum(min(values) for values in remaining_values)
    else:
        for values in itertools.product(*remaining_values):
            if _compare((total + sum(values)) / n, op, target):
                return True
        return False
    return _compare(best / n, op, target)


def _compare(left: float, op: str, right: float) -> bool:
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op in {"=", "=="}:
        return abs(left - right) < 1e-9
    raise ValueError(f"Unsupported operator: {op}")


def _constraint_value(requirement: Requirement, ctype: str) -> Any:
    for constraint in _all_constraints(requirement):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    return None


def _all_constraints(requirement: Requirement) -> list[dict[str, Any]]:
    return list(requirement.hard_constraints) + list(getattr(requirement, "commonsense_constraints", []))


def _resource_index(requirement: Requirement) -> dict[Any, dict[str, Any]]:
    index = {}
    for candidate_set in requirement.candidate_sets.values():
        for candidate in candidate_set.get("candidates", []):
            index[candidate.get("resource_id")] = {"candidate": candidate, "candidate_type": candidate_set.get("candidate_type")}
            index[str(candidate.get("resource_id"))] = {"candidate": candidate, "candidate_type": candidate_set.get("candidate_type")}
    return index


def _resource_id(ref: Any) -> Any:
    if ref in (None, "-", ""):
        return None
    if isinstance(ref, dict):
        return ref.get("resource_id")
    return ref


def _key(candidate: dict[str, Any]) -> Any:
    return candidate.get("resource_id")
