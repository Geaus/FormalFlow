from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asc.llm import ChatLLM
from asc.planner.grounding import normalize_step
from asc.planner.json_utils import parse_json_object
from asc.planner.mock import heuristic_step
from asc.prompts import PromptProvider
from asc.schemas import Requirement
from asc.smt import ConstraintChecker
from asc.trajectory import TrajectoryRecorder


@dataclass(frozen=True)
class PlannerConfig:
    max_repairs_per_step: int = 2
    max_iterations: int = 50
    max_replans: int = 3
    output_dir: Path = Path("outputs")
    mock_llm: bool = False


class SMTGuidedPlanner:
    def __init__(
        self,
        llm: ChatLLM | None,
        prompts: PromptProvider,
        checker: ConstraintChecker,
        config: PlannerConfig,
    ):
        self.llm = llm
        self.prompts = prompts
        self.checker = checker
        self.config = config

    def run(self, requirement: Requirement) -> dict[str, Any]:
        accepted: list[dict[str, Any]] = []
        feedback: list[dict[str, Any]] = []
        recorder = TrajectoryRecorder(requirement, self.config.output_dir)
        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        total_iterations = 0
        total_replans = 0
        stop_reason = "unknown"

        step_index = 0
        while step_index < len(requirement.steps):
            step_spec = requirement.steps[step_index]
            best_step: dict[str, Any] | None = None
            best_result: dict[str, Any] | None = None
            step_accepted = False
            for attempt in range(self.config.max_repairs_per_step + 1):
                if total_iterations >= self.config.max_iterations:
                    stop_reason = "max_iterations_reached"
                    break
                total_iterations += 1
                raw, usage = self._next_step(requirement, accepted, step_spec, feedback)
                _add_usage(token_usage, usage)
                try:
                    step = parse_json_object(raw) if isinstance(raw, str) else raw
                    normalized_step = normalize_step(requirement, step_spec, step)
                    result = self.checker.check_partial(requirement, accepted + [normalized_step])
                    result = _augment_travel_diversity_feedback(self.checker, requirement, accepted + [normalized_step], result)
                except Exception as exc:
                    step = {"_parse_error": str(exc), "_raw": raw}
                    normalized_step = step
                    result = self.checker.rejected([f"Invalid JSON/schema: {exc}"])

                event = {
                    "loop": {
                        "iteration": total_iterations,
                        "phase": "thought_action_observation",
                        "thought": "Generate or repair the next step using previous SMT feedback.",
                        "action": "propose_next_step",
                        "observation": result,
                    },
                    "step_spec": step_spec,
                    "attempt": attempt,
                    "llm_output": raw,
                    "token_usage": usage,
                    "parsed_step": step,
                    "normalized_step": normalized_step,
                    "solver_result": result,
                }
                recorder.add_event(event)
                feedback.append(result)

                if _is_better_result(result, best_result):
                    best_step = normalized_step
                    best_result = result

                if result["status"] == "sat":
                    accepted.append(normalized_step)
                    step_index += 1
                    step_accepted = True
                    break

            if step_accepted:
                continue
            if stop_reason == "max_iterations_reached":
                break

            fallback_step = normalize_step(requirement, step_spec, heuristic_step(requirement, step_spec, accepted))
            fallback_result = self.checker.check_partial(requirement, accepted + [fallback_step])
            fallback_result = _augment_travel_diversity_feedback(self.checker, requirement, accepted + [fallback_step], fallback_result)
            recorder.add_event(
                {
                    "loop": {
                        "iteration": total_iterations,
                        "phase": "policy_fallback_candidate",
                        "thought": "LLM repair attempts did not produce a well-grounded step; try a deterministic candidate-ranking fallback.",
                        "action": "rank_candidates_locally",
                        "observation": fallback_result,
                    },
                    "step_spec": step_spec,
                    "parsed_step": fallback_step,
                    "solver_result": fallback_result,
                }
            )
            if _is_better_result(fallback_result, best_result):
                best_step = fallback_step
                best_result = fallback_result

            rollback_index = _budget_rollback_index(requirement, accepted, best_result)
            if rollback_index is not None and total_replans < self.config.max_replans:
                removed_steps = accepted[rollback_index:]
                accepted = accepted[:rollback_index]
                step_index = rollback_index
                total_replans += 1
                recorder.add_event(
                    {
                        "loop": {
                            "iteration": total_iterations,
                            "phase": "budget_replan_rollback",
                            "thought": "Budget feedback points to an earlier expensive accepted step; roll back and regenerate from that step.",
                            "action": "rollback_accepted_steps",
                            "observation": best_result,
                        },
                        "rollback_to_step_index": rollback_index,
                        "rollback_to_step_spec": requirement.steps[rollback_index] if rollback_index < len(requirement.steps) else None,
                        "removed_steps": removed_steps,
                        "replan_count": total_replans,
                        "solver_result": best_result,
                    }
                )
                feedback.append(
                    {
                        **(best_result or {}),
                        "replan_instruction": {
                            "rollback_to_step_index": rollback_index,
                            "rollback_to_step_id": requirement.steps[rollback_index].get("step_id"),
                            "reason": "Earlier accepted step is a major budget offender. Replan from that step with cheaper resources.",
                        },
                    }
                )
                continue

            if best_step is not None:
                best_step = dict(best_step)
                if best_result and best_result.get("status") != "sat":
                    best_step["_accepted_with_violations"] = True
                if best_step == fallback_step:
                    best_step["_accepted_by_policy_fallback"] = True
                accepted.append(best_step)
                step_index += 1
                recorder.add_event(
                    {
                        "loop": {
                            "iteration": total_iterations,
                            "phase": "fallback_acceptance",
                            "thought": "Repair and replan budgets are exhausted; keep the least-violating step so the final output remains complete.",
                            "action": "accept_best_unsat_step",
                            "observation": best_result,
                        },
                        "step_spec": step_spec,
                        "solver_result": best_result,
                    }
                )
                continue
            stop_reason = stop_reason or "no_step_generated"
            break

        final_check = self.checker.check_final(requirement, accepted)
        if final_check["status"] == "sat":
            stop_reason = "constraints_satisfied"
        elif stop_reason == "unknown":
            stop_reason = "completed_steps_but_constraints_unsatisfied"
        final = self._final(
            requirement,
            accepted,
            final_check["status"] == "sat",
            None if final_check["status"] == "sat" else "; ".join(final_check.get("violations", [])),
            final_check,
            stop_reason=stop_reason,
            iterations=total_iterations,
            replans=total_replans,
            token_usage=token_usage,
        )
        recorder.save(final)
        return final

    def _next_step(
        self,
        requirement: Requirement,
        accepted: list[dict[str, Any]],
        step_spec: dict[str, Any],
        feedback: list[dict[str, Any]],
    ) -> tuple[str | dict[str, Any], dict[str, int]]:
        if self.config.mock_llm:
            return heuristic_step(requirement, step_spec, accepted), {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        if self.llm is None:
            raise ValueError("LLM client is required unless mock_llm=True.")
        messages = self.prompts.step_messages(requirement, accepted, step_spec, feedback)
        result = self.llm.complete_with_usage(messages)
        return result.content, result.usage

    def _final(
        self,
        requirement: Requirement,
        steps: list[dict[str, Any]],
        success: bool,
        error: str | None = None,
        solver_result: dict[str, Any] | None = None,
        stop_reason: str = "unknown",
        iterations: int = 0,
        replans: int = 0,
        token_usage: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        return {
            "requirement_id": requirement.id,
            "dataset": requirement.dataset,
            "success": success,
            "error": error,
            "stop_reason": stop_reason,
            "iterations": iterations,
            "replans": replans,
            "token_usage": token_usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "result": {"steps": steps},
            "solver_result": solver_result,
        }


def _add_usage(total: dict[str, int], usage: dict[str, int]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[key] = total.get(key, 0) + int(usage.get(key, 0) or 0)


def _is_better_result(candidate: dict[str, Any], incumbent: dict[str, Any] | None) -> bool:
    if incumbent is None:
        return True
    return _result_score(candidate) > _result_score(incumbent)


def _result_score(result: dict[str, Any]) -> tuple[int, int, float, int]:
    if result.get("status") == "sat":
        return (1, 0, 0.0, 0)
    details = result.get("violation_details") or []
    budget_excess = max(
        [float(item.get("excess") or 0.0) for item in details if (item.get("constraint") or {}).get("type") == "budget"]
        or [0.0]
    )
    grounding_violations = sum(1 for item in result.get("violations", []) if "grounded in candidate_sets" in str(item))
    return (0, -len(result.get("violations", [])), -budget_excess, -grounding_violations)


def _budget_rollback_index(
    requirement: Requirement,
    accepted: list[dict[str, Any]],
    result: dict[str, Any] | None,
) -> int | None:
    if requirement.dataset.lower() != "travelplanner" or not result:
        return None
    accepted_index = {step.get("step_id"): idx for idx, step in enumerate(accepted)}
    best: tuple[float, int] | None = None
    for detail in result.get("violation_details") or []:
        if (detail.get("constraint") or {}).get("type") != "budget":
            continue
        for offender in detail.get("offending_steps") or []:
            step_id = offender.get("step_id")
            if step_id not in accepted_index:
                continue
            cost = float(offender.get("cost_contribution") or 0.0)
            candidate = (cost, accepted_index[step_id])
            if best is None or candidate[0] > best[0]:
                best = candidate
    return None if best is None else best[1]


def _augment_travel_diversity_feedback(
    checker: ConstraintChecker,
    requirement: Requirement,
    steps: list[dict[str, Any]],
    result: dict[str, Any],
) -> dict[str, Any]:
    if requirement.dataset.lower() != "travelplanner":
        return result
    details = _travel_diversity_details(steps)
    if not details:
        return result
    combined_details = list(result.get("violation_details") or [])
    combined_details.extend(details)
    violations = list(result.get("violations") or [])
    violations.extend(item["message"] for item in details)
    return checker.rejected(violations, combined_details)


def _travel_diversity_details(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    details = []
    details.extend(_duplicate_step_refs(steps, "diverse_restaurants", ("breakfast", "lunch", "dinner")))
    details.extend(_duplicate_attractions(steps))
    return details


def _duplicate_step_refs(steps: list[dict[str, Any]], constraint_type: str, fields: tuple[str, ...]) -> list[dict[str, Any]]:
    seen: dict[Any, dict[str, Any]] = {}
    details = []
    for step in steps:
        for field in fields:
            ref = step.get(field)
            rid = _resource_id(ref)
            if rid is None:
                continue
            if rid in seen:
                first = seen[rid]
                details.append(
                    {
                        "domain": "TravelPlanner",
                        "constraint": {"type": constraint_type, "operator": "no_repeat"},
                        "message": f"{step.get('step_id')} {field} repeats resource {rid} already used in {first.get('step_id')} {first.get('field')}.",
                        "step_id": step.get("step_id"),
                        "field": field,
                        "resource_id": rid,
                        "resource_name": ref.get("name") if isinstance(ref, dict) else None,
                        "first_use": first,
                    }
                )
            else:
                seen[rid] = {"step_id": step.get("step_id"), "field": field}
    return details


def _duplicate_attractions(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[Any, dict[str, Any]] = {}
    details = []
    for step in steps:
        for index, ref in enumerate(step.get("attractions") or []):
            rid = _resource_id(ref)
            if rid is None:
                continue
            if rid in seen:
                first = seen[rid]
                details.append(
                    {
                        "domain": "TravelPlanner",
                        "constraint": {"type": "diverse_attractions", "operator": "no_repeat"},
                        "message": f"{step.get('step_id')} attraction repeats resource {rid} already used in {first.get('step_id')}.",
                        "step_id": step.get("step_id"),
                        "field": "attractions",
                        "resource_id": rid,
                        "resource_name": ref.get("name") if isinstance(ref, dict) else None,
                        "first_use": first,
                        "attraction_index": index,
                    }
                )
            else:
                seen[rid] = {"step_id": step.get("step_id"), "field": "attractions", "attraction_index": index}
    return details


def _resource_id(ref: Any) -> Any:
    if ref in (None, "", "-"):
        return None
    if isinstance(ref, dict):
        return ref.get("resource_id")
    return ref
