from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import multiprocessing as mp
from pathlib import Path
import textwrap
import time
from typing import Any

from asc.llm import ChatLLM
from asc.planner.json_utils import parse_json_object
from asc.schemas import Requirement
from asc.smt import ConstraintChecker
from asc.trajectory import TrajectoryRecorder


@dataclass(frozen=True)
class DirectSMTCodePlannerConfig:
    output_dir: Path = Path("outputs")
    max_repairs: int = 1
    execution_timeout: float = 20.0


class DirectSMTCodePlanner:
    """Ablation planner where the LLM writes executable Z3/Python code without JSON IR."""

    def __init__(
        self,
        llm: ChatLLM | None,
        checker: ConstraintChecker,
        config: DirectSMTCodePlannerConfig,
        mock_llm: bool = False,
    ) -> None:
        self.llm = llm
        self.checker = checker
        self.config = config
        self.mock_llm = mock_llm

    def run(self, requirement: Requirement) -> dict[str, Any]:
        recorder = TrajectoryRecorder(requirement, self.config.output_dir)
        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        attempts: list[dict[str, Any]] = []
        feedback: dict[str, Any] | None = None
        final_check: dict[str, Any] = {"status": "unknown", "violations": []}
        execution_result: dict[str, Any] = {"status": "unknown", "steps": []}
        raw_output: str | None = None
        code: str | None = None
        skeleton_started = time.perf_counter()
        skeleton_messages = _skeleton_messages(requirement)
        if self.mock_llm:
            raw_skeleton_output = json.dumps({"steps": _mock_skeleton(requirement)})
            skeleton_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        else:
            if self.llm is None:
                raise ValueError("LLM client is required unless mock_llm=True.")
            skeleton_result = self.llm.complete_with_usage(skeleton_messages)
            raw_skeleton_output = skeleton_result.content
            skeleton_usage = skeleton_result.usage
        _add_usage(token_usage, skeleton_usage)
        skeleton = _parse_skeleton(requirement, raw_skeleton_output)
        skeleton_event = {
            "phase": "llm_workflow_skeleton",
            "messages": skeleton_messages,
            "raw_output": raw_skeleton_output,
            "skeleton": skeleton,
            "timing": {"attempt_seconds": round(time.perf_counter() - skeleton_started, 6)},
        }
        recorder.add_event(skeleton_event)

        for attempt in range(self.config.max_repairs + 1):
            started = time.perf_counter()
            messages = _code_messages(requirement, skeleton, feedback)
            if self.mock_llm:
                raw_output = json.dumps({"code": _mock_code(requirement)})
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            else:
                if self.llm is None:
                    raise ValueError("LLM client is required unless mock_llm=True.")
                result = self.llm.complete_with_usage(messages)
                raw_output = result.content
                usage = result.usage
            _add_usage(token_usage, usage)

            parse_error = None
            try:
                payload = parse_json_object(raw_output)
                code = str(payload.get("code") or "")
                if not code.strip():
                    raise ValueError("Missing non-empty 'code' field.")
            except Exception as exc:
                parse_error = {"type": type(exc).__name__, "message": str(exc)}
                execution_result = {
                    "status": "invalid_code_payload",
                    "backend": "llm_python_z3",
                    "violations": [f"{type(exc).__name__}: {exc}"],
                    "violation_details": [{"type": "code_payload_parse_error", **parse_error}],
                    "steps": [],
                }
                final_check = {
                    "status": "invalid_code_payload",
                    "violations": execution_result["violations"],
                    "violation_details": execution_result["violation_details"],
                }
            if parse_error is None:
                execution_result = _execute_generated_code(
                    code or "",
                    _runtime_requirement(requirement, skeleton),
                    timeout_seconds=self.config.execution_timeout,
                )
                steps = list(execution_result.get("steps") or [])
                final_check = self.checker.check_final(requirement, steps)

            success = execution_result.get("status") == "executed" and final_check.get("status") == "sat"
            event = {
                "phase": "llm_smt_code_attempt",
                "attempt": attempt,
                "messages": messages,
                "raw_output": raw_output,
                "code": code,
                "execution_result": execution_result,
                "final_check": final_check,
                "success": success,
                "timing": {"attempt_seconds": round(time.perf_counter() - started, 6)},
            }
            attempts.append(event)
            recorder.add_event(event)
            if success:
                break
            feedback = _repair_feedback(code, execution_result, final_check)

        success = execution_result.get("status") == "executed" and final_check.get("status") == "sat"
        run = {
            "requirement_id": requirement.id,
            "dataset": requirement.dataset,
            "method": "ablation_llm_smt_code",
            "success": success,
            "error": None if success else "; ".join(final_check.get("violations") or execution_result.get("violations") or []),
            "stop_reason": "constraints_satisfied" if success else _stop_reason(execution_result, final_check),
            "iterations": len(attempts),
            "replans": max(0, len(attempts) - 1),
            "token_usage": token_usage,
            "raw_skeleton_output": raw_skeleton_output,
            "workflow_skeleton": skeleton,
            "raw_code_output": raw_output,
            "code": code,
            "skeleton_event": skeleton_event,
            "code_attempts": attempts,
            "timing": _timing_summary(attempts),
            "result": {"steps": list(execution_result.get("steps") or [])},
            "solver_result": {
                "status": "sat" if success else execution_result.get("status", "unsat"),
                "backend": "llm_generated_python_z3",
                "violations": [] if success else final_check.get("violations") or execution_result.get("violations") or [],
                "violation_details": final_check.get("violation_details") or execution_result.get("violation_details") or [],
                "final_check": final_check,
            },
        }
        recorder.save(run)
        return run


def _skeleton_messages(requirement: Requirement) -> list[dict[str, str]]:
    system = (
        "You are generating a lightweight workflow skeleton for a constrained workflow composition task. /no_think\n"
        "Return exactly one JSON object with key \"steps\".\n"
        "Do not select service instances, resource_id values, restaurants, hotels, attractions, or transportation resources.\n"
        "Do not solve QoS or catalog selection. Only infer the coarse workflow structure from the user query.\n"
        "Each step must preserve one required step_id and contain a concise function or role label."
    )
    payload: dict[str, Any] = {
        "dataset": requirement.dataset,
        "query": requirement.query,
        "required_step_ids": [step.get("step_id") for step in requirement.steps],
        "output_contract": _skeleton_contract(requirement),
    }
    if requirement.dataset.lower() == "hsc":
        payload["allowed_coarse_functions"] = _hsc_allowed_functions()
        payload["instruction"] = (
            "Infer one HSC coarse function for each required step_id from the query. "
            "Use allowed_coarse_functions when possible. Do not copy any benchmark workflow."
        )
    elif requirement.dataset.lower() == "travelplanner":
        payload["instruction"] = (
            "Create one day-level step for each required day step_id. Use role='travel_day'. "
            "You may include date if it is explicit in the query, but do not select concrete resources."
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]


def _code_messages(requirement: Requirement, skeleton: list[dict[str, Any]], feedback: dict[str, Any] | None) -> list[dict[str, str]]:
    system = (
        "You are writing executable Python code for a constrained workflow-generation ablation. /no_think\n"
        "Return exactly one JSON object with one key: \"code\".\n"
        "The code must define solve(requirement, z3) and return either {\"steps\": [...]} or a list of steps.\n"
        "The runtime passes the full requirement dictionary, the z3 module, and a helper API. Do not read files, use network, or import project modules.\n"
        "The benchmark workflow skeleton is not available. Use only the generated skeleton in requirement['task_steps'] / get_task_steps(requirement).\n"
        "You must use the helper API for catalog access, attributes, cost estimation, and output construction. Do not manually index candidate_sets.\n"
        "The generated steps must use real resource_id values returned by helpers; never invent ids.\n"
        "If no satisfying plan exists, return the best grounded plan you can find, not an empty explanation.\n"
        "Helper API available in the code namespace:\n"
        "- get_task_steps(requirement) -> list of LLM-generated skeleton steps, not benchmark steps.\n"
        "- get_candidates(requirement, step=None, candidate_type=None) -> grounded candidates. For HSC skeleton steps, filters the global catalog by step['function']; Travel can filter by type.\n"
        "- attr(candidate, field, default=0.0) -> nested candidate attribute or top-level value.\n"
        "- cost(candidate, candidate_type=None, people=1) -> estimated numeric cost.\n"
        "- ref(candidate) -> {resource_id, name} or None.\n"
        "- make_hsc_step(step, candidate) -> valid HSC output step.\n"
        "- make_travel_day(step, current_city, transportation, breakfast, lunch, dinner, attractions, accommodation) -> valid TravelPlanner day.\n"
        "- constraint_value(requirement, type_name, default=None) -> value from hard/commonsense constraints.\n"
        "- hsc_score(requirement, candidate) -> QoS-aware service score.\n"
        "- travel_candidates(requirement, candidate_type, city=None, date=None) -> Travel candidates by type.\n"
        "- travel_cities(requirement) -> concrete destination cities with restaurants/attractions/accommodations.\n"
        "- travel_city_for_day(requirement, day_index, fallback=None) -> safe concrete city for a day; never returns None when any Travel city exists.\n"
        "- accommodation_ok(requirement, candidate) -> True when an accommodation satisfies room_type and house_rule constraints, including TravelPlanner aliases such as entire room -> Entire home/apt.\n"
        "- choose_min_cost(candidates, candidate_type=None, people=1, exclude_ids=None, predicate=None) -> cheapest valid candidate.\n"
        "Recommended HSC template: loop over the generated skeleton from get_task_steps(requirement), score global get_candidates(requirement, step) with hsc_score and hard constraints, append make_hsc_step. Do not assume the skeleton functions are the benchmark functions.\n"
        "Recommended Travel template: assign task_steps = get_task_steps(requirement); loop over task_steps; use travel_city_for_day(requirement, i, spec.get('city')) for current_city; never write cities[i] or cities[i+1] directly; use travel_candidates/choose_min_cost for transportation, restaurants, attractions, and accommodations; immediately add each selected restaurant/attraction id to the used set before choosing the next one; include accommodation when i < len(task_steps) - 1 with a relaxed fallback if strict room/house-rule filtering returns none; cover every required cuisine exactly once if possible; append make_travel_day."
    )
    payload = {
        "dataset": requirement.dataset,
        "query": requirement.query,
        "hard_constraints": requirement.hard_constraints,
        "commonsense_constraints": requirement.commonsense_constraints,
        "generated_workflow_skeleton": skeleton,
        "candidate_set_summary": _candidate_set_summary(requirement),
        "output_contract": _output_contract(requirement),
        "code_examples": _code_examples(requirement),
    }
    if requirement.dataset.lower() == "travelplanner":
        payload["travelplanner_final_success_rules"] = [
            "Use concrete city names from travel_cities(requirement) as current_city; do not use a state name such as Florida/Texas as current_city.",
            "Never index cities with cities[i] or cities[i+1]. Use travel_city_for_day(requirement, i) and travel_city_for_day(requirement, i + 1, origin) so long trips with fewer city names do not crash.",
            "current_city must be a concrete city string whenever any city candidate set exists; never output current_city as null.",
            "Every selected restaurant, attraction, and accommodation should be in current_city.",
            "Do not reuse restaurant resource_ids across breakfast/lunch/dinner/days. After selecting breakfast, add its id to used_restaurants before selecting lunch; after selecting lunch, add its id before selecting dinner.",
            "Do not reuse attraction resource_ids across days. Add the first attraction id before selecting the second attraction.",
            "Select accommodation for every day except the final return day. The condition is i < len(task_steps) - 1, not i < len(cities) - 1. If strict room_type/house_rule filtering finds none, choose any grounded accommodation in current_city rather than returning null.",
            "For accommodation filtering, use predicate=lambda c: accommodation_ok(requirement, c). Do not compare room_type with raw substring matching because 'entire room' maps to candidate value 'Entire home/apt'.",
            "Cover all required cuisines across meals when candidates exist.",
            "Respect transportation constraints such as no flight; helper travel_candidates filters banned modes.",
            "Keep all resource_ids returned by helper functions; never synthesize ids.",
        ]
    if feedback:
        payload["feedback_for_repair"] = feedback
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]


def _skeleton_contract(requirement: Requirement) -> dict[str, Any]:
    if requirement.dataset.lower() == "hsc":
        return {
            "steps": [
                {
                    "step_id": "must be one of required_step_ids",
                    "function": "coarse function inferred from query, e.g., text-generation",
                    "description": "short natural-language purpose of the step",
                }
            ]
        }
    return {
        "steps": [
            {
                "step_id": "must be one of required_step_ids, e.g., day_1",
                "role": "travel_day",
                "description": "short day-level travel role; no resource ids",
            }
        ]
    }


@lru_cache(maxsize=1)
def _hsc_catalog_by_function() -> dict[str, list[dict[str, Any]]]:
    path = Path("dataset/HSC/service_catalog.json")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    source = raw.get("services_by_function", raw) if isinstance(raw, dict) else {}
    out: dict[str, list[dict[str, Any]]] = {}
    for function, items in source.items():
        if not isinstance(items, list):
            continue
        normalized = []
        for item in items:
            if not isinstance(item, dict):
                continue
            candidate = dict(item)
            candidate.setdefault("function", function)
            normalized.append(candidate)
        out[str(function)] = normalized
    return out


def _hsc_allowed_functions() -> list[str]:
    path = Path("dataset/HSC/task_description.json")
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return sorted(str(key) for key in raw.keys())
        except Exception:
            pass
    return sorted(_hsc_catalog_by_function().keys())


def _coarse_function(value: Any) -> str:
    return str(value or "").split("/", 1)[0].strip().lower()


def _parse_skeleton(requirement: Requirement, raw_output: str) -> list[dict[str, Any]]:
    try:
        parsed = parse_json_object(raw_output)
        raw_steps = parsed.get("steps") or []
    except Exception:
        raw_steps = []
    required_ids = [str(step.get("step_id")) for step in requirement.steps]
    normalized = []
    for index, step_id in enumerate(required_ids):
        source = raw_steps[index] if index < len(raw_steps) and isinstance(raw_steps[index], dict) else {}
        item = dict(source)
        item["step_id"] = step_id
        if requirement.dataset.lower() == "hsc":
            item["function"] = str(item.get("function") or item.get("role") or item.get("description") or "unknown")
        else:
            item["role"] = str(item.get("role") or "travel_day")
        normalized.append(item)
    return normalized


def _candidate_set_summary(requirement: Requirement) -> dict[str, Any]:
    if requirement.dataset.lower() == "hsc":
        return {
            "global_catalog_by_function": {
                function: len(candidates)
                for function, candidates in sorted(_hsc_catalog_by_function().items())
            }
        }
    summary: dict[str, Any] = {}
    for key, candidate_set in requirement.candidate_sets.items():
        candidates = list(candidate_set.get("candidates") or [])
        summary[key] = {
            "candidate_type": candidate_set.get("candidate_type"),
            "city": candidate_set.get("city"),
            "count": len(candidates),
            "first_candidate_shape": _redact_candidate(candidates[0]) if candidates else None,
        }
    return summary


def _runtime_requirement(requirement: Requirement, skeleton: list[dict[str, Any]]) -> dict[str, Any]:
    runtime = requirement.to_dict()
    runtime["task_steps"] = skeleton
    runtime["task_structure"] = {"steps": skeleton}
    runtime["workflow_skeleton"] = skeleton
    runtime["required_step_ids"] = [step.get("step_id") for step in requirement.steps]
    runtime["output_contract"] = _output_contract(requirement)
    runtime["candidate_set_summary"] = _candidate_set_summary(requirement)
    return runtime


def _redact_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    attrs = candidate.get("attributes") or {}
    return {
        "resource_id": candidate.get("resource_id"),
        "name": candidate.get("name"),
        "function": candidate.get("function"),
        "attribute_keys": sorted(str(key) for key in attrs.keys())[:20],
    }


def _output_contract(requirement: Requirement) -> dict[str, Any]:
    if requirement.dataset.lower() == "hsc":
        return {
            "step_schema": {
                "step_id": "same as task_structure step_id",
                "selected_resource_id": "resource_id from the global HSC service catalog matching the generated skeleton function",
                "selected_resource_name": "candidate name",
                "function": "candidate function",
            },
            "required_step_ids": [step.get("step_id") for step in requirement.steps],
        }
    return {
        "step_schema": {
            "step_id": "same as task_structure step_id, usually day_1",
            "current_city": "city visited on this day",
            "transportation": {"resource_id": "candidate id", "name": "candidate name"},
            "breakfast": "resource ref or null",
            "lunch": "resource ref or null",
            "dinner": "resource ref or null",
            "attractions": "list of resource refs",
            "accommodation": "resource ref or null on final day",
        },
        "required_step_ids": [step.get("step_id") for step in requirement.steps],
    }


def _code_examples(requirement: Requirement) -> dict[str, str]:
    hsc = '''
def solve(requirement, z3):
    steps = []
    used = set()
    for spec in get_task_steps(requirement):
        best = None
        best_score = -10**9
        for c in get_candidates(requirement, spec):
            rid = str(c.get("resource_id"))
            if rid in used:
                continue
            score = hsc_score(requirement, c)
            for hc in requirement.get("hard_constraints", []):
                field = hc.get("field")
                op = hc.get("operator")
                target = float(hc.get("value", 0) or 0)
                value = float(attr(c, field, 0) or 0)
                if op in ["<", "<="]:
                    score += 2.0 if value <= target else -(value - target) * 5
                elif op in [">", ">="]:
                    score += 2.0 if value >= target else -(target - value) * 5
            if score > best_score:
                best = c
                best_score = score
        if best is not None:
            used.add(str(best.get("resource_id")))
            steps.append(make_hsc_step(spec, best))
    return {"steps": steps}
'''.strip()
    travel = '''
def solve(requirement, z3):
    people = int(constraint_value(requirement, "people_number", 1) or 1)
    origin = constraint_value(requirement, "origin", None)
    required_cuisines = list(constraint_value(requirement, "cuisine", []) or [])
    used_restaurants = set()
    used_attractions = set()
    steps = []
    task_steps = get_task_steps(requirement)
    for i, spec in enumerate(task_steps):
        current_city = travel_city_for_day(requirement, i, spec.get("current_city") or spec.get("city") or origin)
        prev_city = origin if i == 0 else travel_city_for_day(requirement, i - 1, current_city)
        next_city = origin if i == len(task_steps) - 1 else travel_city_for_day(requirement, i + 1, current_city)
        date = spec.get("date")
        transport = choose_min_cost(
            travel_candidates(requirement, "transportation", origin=prev_city, destination=next_city, date=date),
            "transportation",
            people,
        )
        def restaurant_for(cuisine=None):
            choice = choose_min_cost(
                travel_candidates(requirement, "restaurant", city=current_city),
                "restaurant",
                people,
                used_restaurants,
                lambda c: cuisine is None or cuisine.lower() in str(attr(c, "Cuisines", "")).lower(),
            )
            if choice is None and cuisine is not None:
                choice = choose_min_cost(
                    travel_candidates(requirement, "restaurant", city=current_city),
                    "restaurant",
                    people,
                    used_restaurants,
                )
            return choice
        breakfast = None if i == 0 else restaurant_for(None)
        if breakfast:
            used_restaurants.add(str(breakfast.get("resource_id")))
        lunch = restaurant_for(required_cuisines.pop(0) if required_cuisines else None)
        if lunch:
            used_restaurants.add(str(lunch.get("resource_id")))
        dinner = restaurant_for(required_cuisines.pop(0) if required_cuisines else None)
        if dinner:
            used_restaurants.add(str(dinner.get("resource_id")))
        attraction_pool = travel_candidates(requirement, "attraction", city=current_city)
        a1 = choose_min_cost(attraction_pool, "attraction", people, used_attractions)
        if a1:
            used_attractions.add(str(a1.get("resource_id")))
        a2 = choose_min_cost(attraction_pool, "attraction", people, used_attractions)
        if a2:
            used_attractions.add(str(a2.get("resource_id")))
        accommodation = None
        if i < len(task_steps) - 1:
            accommodation = choose_min_cost(
                travel_candidates(requirement, "accommodation", city=current_city),
                "accommodation",
                people,
                predicate=lambda c: accommodation_ok(requirement, c),
            )
            if accommodation is None:
                accommodation = choose_min_cost(
                    travel_candidates(requirement, "accommodation", city=current_city),
                    "accommodation",
                    people,
                )
        steps.append(make_travel_day(spec, current_city, transport, breakfast, lunch, dinner, [a1, a2], accommodation))
    return {"steps": steps}
'''.strip()
    return {"hsc": hsc} if requirement.dataset.lower() == "hsc" else {"travelplanner": travel}


def _execute_generated_code(code: str, requirement: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
    ctx = mp.get_context("fork")
    queue: mp.Queue = ctx.Queue()
    process = ctx.Process(target=_code_worker, args=(code, requirement, queue))
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join(1)
        return {
            "status": "code_timeout",
            "backend": "llm_python_z3",
            "violations": [f"Generated code exceeded {timeout_seconds:.1f}s timeout."],
            "violation_details": [{"type": "code_timeout", "timeout_seconds": timeout_seconds}],
            "steps": [],
        }
    if queue.empty():
        return {
            "status": "code_runtime_error",
            "backend": "llm_python_z3",
            "violations": ["Generated code produced no result."],
            "violation_details": [{"type": "missing_worker_result"}],
            "steps": [],
        }
    return queue.get()


def _code_worker(code: str, requirement: dict[str, Any], queue: Any) -> None:
    try:
        try:
            import z3  # type: ignore
        except ModuleNotFoundError:
            z3 = None  # type: ignore

        namespace: dict[str, Any] = {
            "__builtins__": _safe_builtins(),
            "math": math,
            "z3": z3,
            **_helper_namespace(),
        }
        exec(code, namespace, namespace)
        solve = namespace.get("solve")
        if not callable(solve):
            raise ValueError("Generated code must define solve(requirement, z3).")
        result = solve(_wrap_attrdict(requirement), z3)
        if isinstance(result, list):
            steps = result
        elif isinstance(result, dict):
            steps = result.get("steps") or []
        else:
            raise TypeError("solve() must return a list or a dict with key 'steps'.")
        if not isinstance(steps, list):
            raise TypeError("Returned steps must be a list.")
        queue.put({"status": "executed", "backend": "llm_python_z3", "violations": [], "violation_details": [], "steps": steps})
    except Exception as exc:
        queue.put(
            {
                "status": "code_runtime_error",
                "backend": "llm_python_z3",
                "violations": [f"{type(exc).__name__}: {exc}"],
                "violation_details": [{"type": type(exc).__name__, "message": str(exc)}],
                "steps": [],
            }
        )


def _helper_namespace() -> dict[str, Any]:
    return {
        "get_task_steps": _helper_get_task_steps,
        "get_candidates": _helper_get_candidates,
        "attr": _helper_attr,
        "cost": _helper_cost,
        "ref": _helper_ref,
        "make_hsc_step": _helper_make_hsc_step,
        "make_travel_day": _helper_make_travel_day,
        "constraint_value": _helper_constraint_value,
        "hsc_score": _helper_hsc_score,
        "travel_candidates": _helper_travel_candidates,
        "travel_cities": _helper_travel_cities,
        "travel_city_for_day": _helper_travel_city_for_day,
        "accommodation_ok": _helper_accommodation_ok,
        "choose_min_cost": _helper_choose_min_cost,
    }


class _AttrDict(dict):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _wrap_attrdict(value: Any) -> Any:
    if isinstance(value, dict):
        return _AttrDict({key: _wrap_attrdict(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_wrap_attrdict(item) for item in value]
    return value


def _helper_get_task_steps(requirement: dict[str, Any]) -> list[dict[str, Any]]:
    task_structure = requirement.get("task_structure") or {}
    steps = requirement.get("task_steps") or task_structure.get("steps") or requirement.get("steps") or []
    return [step for step in steps if isinstance(step, dict)]


def _helper_get_candidates(
    requirement: dict[str, Any],
    step: dict[str, Any] | None = None,
    candidate_type: str | None = None,
) -> list[dict[str, Any]]:
    if str(requirement.get("dataset", "")).lower() == "travelplanner":
        return _helper_travel_candidates(requirement, candidate_type or "", date=(step or {}).get("date"))
    if str(requirement.get("dataset", "")).lower() == "hsc":
        catalog = _hsc_catalog_by_function()
        if step:
            function = str(step.get("function") or step.get("required_function") or step.get("role") or "")
            coarse = _coarse_function(function)
            matches = []
            for catalog_function, candidates in catalog.items():
                if _coarse_function(catalog_function) == coarse:
                    matches.extend(candidates)
            if matches:
                return matches
        out = []
        for candidates in catalog.values():
            out.extend(candidates)
        return out
    candidate_sets = requirement.get("candidate_sets") or {}
    if step:
        set_id = step.get("candidate_set_id") or step.get("step_id")
        candidates = candidate_sets.get(set_id, {}).get("candidates", [])
        return [candidate for candidate in candidates if isinstance(candidate, dict)]
    out = []
    for candidate_set in candidate_sets.values():
        for candidate in candidate_set.get("candidates", []):
            if isinstance(candidate, dict):
                out.append(candidate)
    return out


def _helper_attr(candidate: dict[str, Any] | None, field: str | None, default: Any = 0.0) -> Any:
    if not isinstance(candidate, dict) or not field:
        return default
    if field in candidate:
        return candidate.get(field, default)
    attrs = candidate.get("attributes") or {}
    if isinstance(attrs, dict):
        return attrs.get(field, default)
    return default


def _helper_cost(candidate: dict[str, Any] | None, candidate_type: str | None = None, people: int = 1) -> float:
    if not isinstance(candidate, dict):
        return float("inf")
    if _helper_attr(candidate, "available", True) is False:
        return float("inf")
    ctype = candidate_type or str(candidate.get("candidate_type") or "")
    people = max(1, int(people or 1))
    if ctype == "transportation":
        return float(_helper_attr(candidate, "Price", _helper_attr(candidate, "cost", 0.0)) or 0.0) * people
    if ctype == "restaurant":
        return float(_helper_attr(candidate, "Average Cost", 0.0) or 0.0) * people
    if ctype == "accommodation":
        occupancy = float(_helper_attr(candidate, "maximum occupancy", people) or people or 1)
        rooms = max(1, math.ceil(people / occupancy)) if occupancy else 1
        return float(_helper_attr(candidate, "price", 0.0) or 0.0) * rooms
    return 0.0


def _helper_ref(candidate: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(candidate, dict):
        return None
    return {"resource_id": candidate.get("resource_id"), "name": candidate.get("name")}


def _helper_make_hsc_step(step: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "step_id": step.get("step_id"),
        "selected_resource_id": candidate.get("resource_id"),
        "selected_resource_name": candidate.get("name"),
        "function": candidate.get("function") or step.get("function") or step.get("required_function"),
    }


def _helper_make_travel_day(
    step: dict[str, Any],
    current_city: Any,
    transportation: dict[str, Any] | None,
    breakfast: dict[str, Any] | None,
    lunch: dict[str, Any] | None,
    dinner: dict[str, Any] | None,
    attractions: list[dict[str, Any] | None] | None,
    accommodation: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "step_id": step.get("step_id"),
        "current_city": current_city,
        "transportation": _helper_ref(transportation),
        "breakfast": _helper_ref(breakfast),
        "lunch": _helper_ref(lunch),
        "dinner": _helper_ref(dinner),
        "attractions": [_helper_ref(item) for item in attractions or [] if item],
        "accommodation": _helper_ref(accommodation),
    }


def _helper_constraint_value(requirement: dict[str, Any], type_name: str, default: Any = None) -> Any:
    values = []
    for constraint in list(requirement.get("hard_constraints") or []) + list(requirement.get("commonsense_constraints") or []):
        if not isinstance(constraint, dict):
            continue
        if constraint.get("type") == type_name:
            values.append(constraint.get("value"))
    if not values:
        return default
    if type_name == "cuisine":
        out = []
        for value in values:
            if isinstance(value, list):
                out.extend(value)
            else:
                out.append(value)
        return out
    return values[-1]


def _helper_hsc_score(requirement: dict[str, Any], candidate: dict[str, Any]) -> float:
    fields = {
        "average number of downloads": "normalized_downloads",
        "average number of likes": "normalized_likes",
        "average response time": "normalized_response_times",
        "average waiting time": "normalized_waiting_times",
        "reliability": "reliabilities",
        "successability": "successabilities",
    }
    minimize = {"normalized_response_times", "normalized_waiting_times"}
    score = 0.0
    used = False
    for metric, weight in (requirement.get("obj_func") or {}).items():
        field = fields.get(metric)
        weight = float(weight or 0.0)
        if not field or weight == 0.0:
            continue
        value = float(_helper_attr(candidate, field, 0.0) or 0.0)
        score += weight * ((1.0 - value) if field in minimize else value)
        used = True
    if used:
        return score
    return (
        float(_helper_attr(candidate, "normalized_downloads", 0.0) or 0.0)
        + float(_helper_attr(candidate, "normalized_likes", 0.0) or 0.0)
        + float(_helper_attr(candidate, "reliabilities", 0.0) or 0.0)
        + float(_helper_attr(candidate, "successabilities", 0.0) or 0.0)
        - float(_helper_attr(candidate, "normalized_response_times", 0.0) or 0.0)
        - float(_helper_attr(candidate, "normalized_waiting_times", 0.0) or 0.0)
    )


def _helper_travel_candidates(
    requirement: dict[str, Any],
    candidate_type: str,
    city: str | None = None,
    date: str | None = None,
    origin: str | None = None,
    destination: str | None = None,
    **_: Any,
) -> list[dict[str, Any]]:
    aliases = {
        "restaurant": {"restaurant", "restaurants"},
        "attraction": {"attraction", "attractions"},
        "accommodation": {"accommodation", "accommodations"},
        "transportation": {"transportation", "transport"},
    }
    allowed = aliases.get(candidate_type, {candidate_type})
    out = []
    city_filtered = []
    for key, candidate_set in (requirement.get("candidate_sets") or {}).items():
        ctype = candidate_set.get("candidate_type")
        if ctype not in allowed:
            continue
        if date and ctype == "transportation" and date not in str(key) and not str(key).endswith(":ground"):
            continue
        if ctype == "transportation" and (origin or destination):
            key_norm = _norm_token(str(key))
            if origin and _norm_token(str(origin)) not in key_norm:
                continue
            if destination and _norm_token(str(destination)) not in key_norm:
                continue
        candidates = [candidate for candidate in candidate_set.get("candidates", []) if isinstance(candidate, dict)]
        if ctype == "transportation":
            candidates = [candidate for candidate in candidates if _helper_transport_allowed(requirement, candidate)]
        if city and ctype in {"restaurant", "attraction", "accommodation"}:
            matched = str(key).endswith(f":{city}")
            set_city = candidate_set.get("city")
            if set_city:
                matched = matched or _norm_token(str(set_city)) == _norm_token(str(city))
            if matched:
                city_filtered.extend(candidates)
            out.extend(candidates)
            continue
        out.extend(candidates)
    if city and city_filtered:
        return city_filtered
    return out


def _helper_travel_cities(requirement: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    for key, candidate_set in (requirement.get("candidate_sets") or {}).items():
        ctype = candidate_set.get("candidate_type")
        if ctype not in {"restaurant", "attraction", "accommodation"}:
            continue
        city = candidate_set.get("city")
        if not city and ":" in str(key):
            city = str(key).rsplit(":", 1)[-1]
        if not city:
            continue
        city = str(city)
        counts[city] = counts.get(city, 0) + len(candidate_set.get("candidates", []) or [])
    return [city for city, _ in sorted(counts.items(), key=lambda item: item[1], reverse=True)]


def _helper_travel_city_for_day(requirement: dict[str, Any], day_index: int, fallback: Any = None) -> Any:
    cities = _helper_travel_cities(requirement)
    if cities:
        index = max(0, min(int(day_index or 0), len(cities) - 1))
        return cities[index]
    return fallback


def _helper_accommodation_ok(requirement: dict[str, Any], candidate: dict[str, Any] | None) -> bool:
    if not isinstance(candidate, dict):
        return False
    room_rule = _helper_constraint_value(requirement, "room_type", None)
    house_rule = _helper_constraint_value(requirement, "house_rule", None)
    if room_rule:
        expected = {
            "shared room": "shared room",
            "private room": "private room",
            "entire room": "entire home/apt",
            "entire home": "entire home/apt",
            "entire apartment": "entire home/apt",
        }.get(str(room_rule).lower(), str(room_rule).lower())
        actual = str(_helper_attr(candidate, "room type", "") or "").lower()
        if expected not in actual:
            return False
    if house_rule:
        actual_rules = str(_helper_attr(candidate, "house_rules", "") or "").lower()
        if str(house_rule).lower() in actual_rules:
            return False
    return True


def _helper_transport_allowed(requirement: dict[str, Any], candidate: dict[str, Any]) -> bool:
    mode = str(candidate.get("mode") or _helper_attr(candidate, "mode", "") or _helper_attr(candidate, "Type", "")).lower()
    rid = str(candidate.get("resource_id") or "").lower()
    text = f"{mode} {rid}"
    for constraint in list(requirement.get("hard_constraints") or []) + list(requirement.get("commonsense_constraints") or []):
        if not isinstance(constraint, dict) or constraint.get("type") != "transportation":
            continue
        value = str(constraint.get("value") or "").lower()
        if value.startswith("no "):
            banned = value[3:].strip()
            if banned and banned in text:
                return False
        elif value and value not in text:
            return False
    return True


def _helper_choose_min_cost(
    candidates: list[dict[str, Any]],
    candidate_type: str | None = None,
    people: int = 1,
    exclude_ids: set[Any] | None = None,
    predicate: Any = None,
) -> dict[str, Any] | None:
    exclude_ids = exclude_ids or set()
    filtered = []
    for candidate in candidates or []:
        if not isinstance(candidate, dict):
            continue
        if str(candidate.get("resource_id")) in {str(item) for item in exclude_ids}:
            continue
        if predicate is not None:
            try:
                if not predicate(candidate):
                    continue
            except Exception:
                continue
        filtered.append(candidate)
    return min(filtered, key=lambda item: _helper_cost(item, candidate_type, people), default=None)


def _norm_token(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _safe_builtins() -> dict[str, Any]:
    allowed = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }
    allowed["__import__"] = _safe_import
    return allowed


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: tuple[str, ...] = (), level: int = 0) -> Any:
    if name in {"z3", "math", "itertools", "functools"}:
        return __import__(name, globals_, locals_, fromlist, level)
    raise ImportError(f"Import {name!r} is not allowed in this ablation runtime.")


def _repair_feedback(code: str | None, execution_result: dict[str, Any], final_check: dict[str, Any]) -> dict[str, Any]:
    return {
        "previous_code": _truncate(code or "", 5000),
        "execution_status": execution_result.get("status"),
        "execution_violations": execution_result.get("violation_details") or execution_result.get("violations") or [],
        "final_check_status": final_check.get("status"),
        "final_check_violations": final_check.get("violation_details") or final_check.get("violations") or [],
        "instruction": (
            "Repair the Python/Z3 code. Keep the same solve(requirement, z3) entry point. "
            "Use the provided helper API instead of manually indexing candidate_sets. "
            "Use only resource_id values returned by helpers; fix runtime errors and constraint violations."
        ),
    }


def _mock_skeleton(requirement: Requirement) -> list[dict[str, Any]]:
    steps = []
    for spec in requirement.steps:
        item = {"step_id": spec.get("step_id")}
        if requirement.dataset.lower() == "hsc":
            item["function"] = str(spec.get("required_function") or "").split("/", 1)[0]
            item["description"] = item["function"]
        else:
            item["role"] = "travel_day"
            item["description"] = "plan one itinerary day"
            if spec.get("date"):
                item["date"] = spec.get("date")
        steps.append(item)
    return steps


def _mock_code(requirement: Requirement) -> str:
    if requirement.dataset.lower() == "hsc":
        return textwrap.dedent(
            """
            def solve(requirement, z3):
                steps = []
                for spec in requirement.get("task_structure", {}).get("steps", []):
                    key = spec.get("candidate_set_id") or spec.get("step_id")
                    candidates = requirement.get("candidate_sets", {}).get(key, {}).get("candidates", [])
                    if not candidates:
                        continue
                    candidate = candidates[0]
                    steps.append({
                        "step_id": spec.get("step_id"),
                        "selected_resource_id": candidate.get("resource_id"),
                        "selected_resource_name": candidate.get("name"),
                        "function": candidate.get("function") or spec.get("required_function"),
                    })
                return {"steps": steps}
            """
        ).strip()
    return textwrap.dedent(
        """
        def solve(requirement, z3):
            steps = []
            task_steps = requirement.get("task_structure", {}).get("steps", [])
            candidate_sets = requirement.get("candidate_sets", {})
            def ref(candidate):
                return None if not candidate else {"resource_id": candidate.get("resource_id"), "name": candidate.get("name")}
            def first(prefix):
                for key, value in candidate_sets.items():
                    if key.startswith(prefix):
                        candidates = value.get("candidates", [])
                        if candidates:
                            return candidates[0]
                return None
            for index, spec in enumerate(task_steps):
                steps.append({
                    "step_id": spec.get("step_id"),
                    "current_city": spec.get("current_city") or spec.get("city"),
                    "transportation": ref(first("transportation:")),
                    "breakfast": None if index == 0 else ref(first("restaurants:")),
                    "lunch": ref(first("restaurants:")),
                    "dinner": ref(first("restaurants:")),
                    "attractions": [ref(first("attractions:"))] if first("attractions:") else [],
                    "accommodation": None if index == len(task_steps) - 1 else ref(first("accommodations:")),
                })
            return {"steps": steps}
        """
    ).strip()


def _stop_reason(execution_result: dict[str, Any], final_check: dict[str, Any]) -> str:
    if str(execution_result.get("status", "")).startswith("code_") or execution_result.get("status") == "invalid_code_payload":
        return str(execution_result.get("status"))
    if final_check.get("status") != "sat":
        return "generated_code_constraints_unsatisfied"
    return "generated_code_unknown_failure"


def _timing_summary(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float((attempt.get("timing") or {}).get("attempt_seconds", 0.0)) for attempt in attempts]
    return {
        "num_attempts": len(attempts),
        "total_attempt_seconds": round(sum(values), 6),
        "avg_attempt_seconds": round(sum(values) / len(values), 6) if values else 0.0,
    }


def _add_usage(total: dict[str, int], usage: dict[str, int]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[key] = int(total.get(key, 0)) + int(usage.get(key, 0) or 0)


def _truncate(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[:limit] + "\n...<truncated>"
