from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

from asc.baselines.candidates import candidate_payload, compact_record, all_candidate_records
from asc.baselines.greedy import greedy_steps
from asc.baselines.retrieval import CandidateRetriever
from asc.llm import ChatLLM
from asc.planner.grounding import normalize_step
from asc.planner.json_utils import parse_json_object
from asc.planner.mock import heuristic_step
from asc.schemas import Requirement
from asc.smt import ConstraintChecker
from asc.trajectory import TrajectoryRecorder


@dataclass(frozen=True)
class BaselineConfig:
    mode: str
    output_dir: Path = Path("outputs")
    prompt_dir: Path = Path("prompts/baselines")
    candidate_limit: int = 20
    rag_top_k: int = 10
    max_repairs: int = 1
    mock_llm: bool = False
    embedding_model_path: Path = Path("models/bge-small-en-v1.5")


class CandidateBaselinePlanner:
    """Workflow baselines for candidate-set LLM methods and deterministic greedy search."""

    def __init__(
        self,
        llm: ChatLLM | None,
        checker: ConstraintChecker,
        config: BaselineConfig,
    ):
        if config.mode not in {"direct", "rag", "workteam", "greedy", "llm_check"}:
            raise ValueError("Baseline mode must be one of: direct, rag, workteam, greedy, llm_check.")
        self.llm = llm
        self.checker = checker
        self.config = config
        self.retriever = CandidateRetriever(config.embedding_model_path) if config.mode in {"direct", "rag", "workteam", "llm_check"} else None

    def run(self, requirement: Requirement) -> dict[str, Any]:
        recorder = TrajectoryRecorder(requirement, self.config.output_dir)
        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        events = []
        started = time.perf_counter()
        try:
            if self.config.mode == "greedy":
                steps = greedy_steps(requirement)
                event = {
                    "phase": "greedy_search",
                    "mode": self.config.mode,
                    "normalized_steps": steps,
                }
                recorder.add_event(event)
                events.append(event)
            elif self.config.mock_llm:
                steps = _mock_steps(requirement)
                event = {
                    "phase": "baseline_mock",
                    "mode": self.config.mode,
                    "parsed": {"steps": steps},
                    "normalized_steps": steps,
                }
                recorder.add_event(event)
                events.append(event)
            elif self.config.mode == "workteam":
                steps, usage, workteam_events = self._run_workteam(requirement)
                _add_usage(token_usage, usage)
                for event in workteam_events:
                    recorder.add_event(event)
                    events.append(event)
            elif self.config.mode == "llm_check":
                steps, usage, check_events = self._run_llm_check(requirement)
                _add_usage(token_usage, usage)
                for event in check_events:
                    recorder.add_event(event)
                    events.append(event)
            else:
                steps, usage, event = self._run_single_pass(requirement)
                _add_usage(token_usage, usage)
                recorder.add_event(event)
                events.append(event)
            final_check = self.checker.check_final(requirement, steps)
            success = final_check.get("status") == "sat"
            run = {
                "requirement_id": requirement.id,
                "dataset": requirement.dataset,
                "method": _method_name(self.config.mode),
                "success": success,
                "error": None if success else "; ".join(final_check.get("violations") or []),
                "stop_reason": "constraints_satisfied" if success else "baseline_constraints_unsatisfied",
                "iterations": len(events),
                "replans": 0,
                "token_usage": token_usage,
                "timing": {"total_seconds": round(time.perf_counter() - started, 6)},
                "result": {"steps": steps},
                "solver_result": final_check,
            }
        except Exception as exc:
            run = {
                "requirement_id": requirement.id,
                "dataset": requirement.dataset,
                "method": _method_name(self.config.mode),
                "success": False,
                "error": f"{type(exc).__name__}: {exc}",
                "stop_reason": "baseline_exception",
                "iterations": len(events),
                "replans": 0,
                "token_usage": token_usage,
                "timing": {"total_seconds": round(time.perf_counter() - started, 6)},
                "result": {"steps": []},
                "solver_result": {"status": "unknown", "violations": [str(exc)], "violation_details": []},
            }
        recorder.save(run)
        return run

    def _run_single_pass(self, requirement: Requirement) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
        if requirement.dataset.lower() == "hsc" and self.config.mode == "direct":
            return self._run_hsc_planner_filler(requirement, mode="direct")
        if requirement.dataset.lower() == "hsc" and self.config.mode == "rag":
            return self._run_hsc_query_rag(requirement)

        retrieved = None
        phase = "direct_candidate_generation"
        if self.config.mode == "rag":
            phase = "rag_candidate_generation"
            phase = "rag_candidate_generation_without_embedding"
        messages = _candidate_messages(
            requirement,
            mode=self.config.mode,
            candidates=candidate_payload(
                requirement,
                limit_per_set=self.config.candidate_limit,
                retrieved=retrieved,
            ),
        )
        raw, usage = self._complete(messages)
        parsed = parse_json_object(raw)
        steps = _normalize_steps(requirement, parsed.get("steps") or [])
        event = {
            "phase": phase,
            "mode": self.config.mode,
            "messages": messages,
            "llm_output": raw,
            "parsed": parsed,
            "normalized_steps": steps,
            "retrieved_step_ids": {key: len(value) for key, value in (retrieved or {}).items()},
        }
        return steps, usage, event

    def _run_single_pass_as_mode(
        self,
        requirement: Requirement,
        *,
        mode: str,
    ) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
        messages = _candidate_messages(
            requirement,
            mode=mode,
            candidates=candidate_payload(
                requirement,
                limit_per_set=self.config.candidate_limit,
            ),
        )
        raw, usage = self._complete(messages)
        parsed = parse_json_object(raw)
        steps = _normalize_steps(requirement, parsed.get("steps") or [])
        event = {
            "phase": f"{mode}_candidate_generation",
            "mode": mode,
            "messages": messages,
            "llm_output": raw,
            "parsed": parsed,
            "normalized_steps": steps,
            "retrieved_step_ids": {},
        }
        return steps, usage, event

    def _run_llm_check(self, requirement: Requirement) -> tuple[list[dict[str, Any]], dict[str, int], list[dict[str, Any]]]:
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        events = []
        if requirement.dataset.lower() == "hsc":
            steps, usage, event = self._run_hsc_planner_filler(requirement, mode="llm_check")
        else:
            steps, usage, event = self._run_single_pass_as_mode(requirement, mode="llm_check")
        _add_usage(usage_total, usage)
        check = self.checker.check_final(requirement, steps)
        event = {
            **event,
            "phase": "llm_check_initial_generation",
            "smt_check": check,
        }
        events.append(event)
        if check.get("status") == "sat":
            return steps, usage_total, events

        candidates = _event_candidates(event)
        for repair_index in range(self.config.max_repairs):
            repair_messages = _llm_check_repair_messages(
                requirement,
                previous_workflow={"steps": steps},
                checker_feedback=check,
                candidates=candidates,
                repair_index=repair_index,
            )
            raw, usage = self._complete(repair_messages)
            _add_usage(usage_total, usage)
            parsed = parse_json_object(raw)
            repaired_steps = _normalize_steps(requirement, parsed.get("steps") or [])
            repaired_check = self.checker.check_final(requirement, repaired_steps)
            events.append(
                {
                    "phase": "llm_check_feedback_repair",
                    "repair_index": repair_index,
                    "messages": repair_messages,
                    "checker_feedback": check,
                    "llm_output": raw,
                    "parsed": parsed,
                    "normalized_steps": repaired_steps,
                    "smt_check": repaired_check,
                }
            )
            steps = repaired_steps
            check = repaired_check
            if check.get("status") == "sat":
                break
        return steps, usage_total, events

    def _run_hsc_query_rag(self, requirement: Requirement) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
        assert self.retriever is not None
        retrieved_records = self.retriever.retrieve_hsc_global(requirement.query, top_k=self.config.rag_top_k)
        candidates = _same_candidates_for_hsc_steps(requirement, retrieved_records)
        messages = _candidate_messages(requirement, mode="rag", candidates=candidates)
        raw, usage = self._complete(messages)
        parsed = parse_json_object(raw)
        steps = _normalize_steps(requirement, parsed.get("steps") or [])
        event = {
            "phase": "hsc_query_rag_global_catalog",
            "mode": self.config.mode,
            "messages": messages,
            "llm_output": raw,
            "parsed": parsed,
            "normalized_steps": steps,
            "retrieved_global_count": len(retrieved_records),
        }
        return steps, usage, event

    def _run_hsc_planner_filler(
        self,
        requirement: Requirement,
        *,
        mode: str,
    ) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
        assert self.retriever is not None
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        plan_messages = _hsc_function_plan_messages(requirement, mode=mode)
        plan_raw, usage = self._complete(plan_messages)
        _add_usage(usage_total, usage)
        plan = parse_json_object(plan_raw)
        workflow_plan = _workflow_plan_items(plan)
        retrieved = self.retriever.retrieve_hsc_for_plan(
            requirement,
            workflow_plan,
            top_k=self.config.rag_top_k,
        )
        fill_messages = _candidate_messages(
            requirement,
            mode=mode,
            candidates=_records_payload_for_hsc_steps(requirement, retrieved),
            workflow_plan=workflow_plan,
        )
        fill_raw, usage = self._complete(fill_messages)
        _add_usage(usage_total, usage)
        filled = parse_json_object(fill_raw)
        steps = _normalize_steps(requirement, filled.get("steps") or [])
        event = {
            "phase": "hsc_function_planning_then_global_filling",
            "mode": mode,
            "planner_messages": plan_messages,
            "planner_output": plan_raw,
            "planner_parsed": plan,
            "filler_messages": fill_messages,
            "filler_output": fill_raw,
            "filler_parsed": filled,
            "normalized_steps": steps,
            "retrieved_step_counts": {key: len(value) for key, value in retrieved.items()},
        }
        return steps, usage_total, event

    def _run_workteam(self, requirement: Requirement) -> tuple[list[dict[str, Any]], dict[str, int], list[dict[str, Any]]]:
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        events = []

        supervisor_messages = _supervisor_messages(requirement)
        supervisor_raw, usage = self._complete(supervisor_messages)
        _add_usage(usage_total, usage)
        supervisor = parse_json_object(supervisor_raw)
        events.append(
            {
                "phase": "workteam_supervisor",
                "messages": supervisor_messages,
                "llm_output": supervisor_raw,
                "parsed": supervisor,
            }
        )

        orchestrator_messages = _orchestrator_messages(requirement, supervisor)
        orchestrator_raw, usage = self._complete(orchestrator_messages)
        _add_usage(usage_total, usage)
        orchestration = parse_json_object(orchestrator_raw)
        events.append(
            {
                "phase": "workteam_orchestrator",
                "messages": orchestrator_messages,
                "llm_output": orchestrator_raw,
                "parsed": orchestration,
            }
        )

        candidates = candidate_payload(requirement, limit_per_set=self.config.candidate_limit)
        tool_report = {}
        if requirement.dataset.lower() == "hsc":
            assert self.retriever is not None
            retrieved = self.retriever.retrieve_hsc_for_plan(
                requirement,
                _workflow_plan_items(orchestration),
                top_k=self.config.rag_top_k,
            )
            retrieved = _rank_hsc_records_by_constraints(requirement, retrieved)
            candidates = _records_payload_for_hsc_steps(requirement, retrieved)
            tool_report = _hsc_tool_report(requirement, retrieved)
        else:
            candidates, tool_report = _workteam_travel_tool_candidates(
                requirement,
                limit_per_group=max(8, self.config.rag_top_k),
            )

        filler_messages = _filler_messages(
            requirement,
            supervisor,
            orchestration,
            candidates,
            tool_report=tool_report,
        )
        filler_raw, usage = self._complete(filler_messages)
        _add_usage(usage_total, usage)
        filled = parse_json_object(filler_raw)
        steps = _normalize_steps(requirement, filled.get("steps") or [])
        events.append(
            {
                "phase": "workteam_filler",
                "messages": filler_messages,
                "llm_output": filler_raw,
                "parsed": filled,
                "normalized_steps": steps,
            }
        )
        reflection = _workteam_reflection(requirement, steps, self.checker)
        if reflection.get("needs_revision") and self.config.max_repairs > 0:
            repair_messages = _filler_messages(
                requirement,
                supervisor,
                orchestration,
                candidates,
                tool_report=tool_report,
                reflection=reflection,
            )
            repair_raw, usage = self._complete(repair_messages)
            _add_usage(usage_total, usage)
            repaired = parse_json_object(repair_raw)
            repaired_steps = _normalize_steps(requirement, repaired.get("steps") or [])
            repaired_reflection = _workteam_reflection(requirement, repaired_steps, self.checker)
            if _reflection_score(repaired_reflection) >= _reflection_score(reflection):
                steps = repaired_steps
            events.append(
                {
                    "phase": "workteam_reflection_repair",
                    "messages": repair_messages,
                    "reflection": reflection,
                    "llm_output": repair_raw,
                    "parsed": repaired,
                    "normalized_steps": repaired_steps,
                    "repair_reflection": repaired_reflection,
                    "accepted": steps == repaired_steps,
                }
            )
        return steps, usage_total, events

    def _complete(self, messages: list[dict[str, str]]) -> tuple[str, dict[str, int]]:
        if self.llm is None:
            raise ValueError("LLM client is required unless mock_llm=True.")
        result = self.llm.complete_with_usage(messages)
        return result.content, result.usage


def _candidate_messages(
    requirement: Requirement,
    *,
    mode: str,
    candidates: dict[str, Any],
    workflow_plan: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    if requirement.dataset.lower() == "hsc":
        method = "globally retrieved services" if mode == "rag" else "services retrieved for the planned functions"
    else:
        method = "RAG-filtered candidate services" if mode == "rag" else "provided candidate services"
    return [
        {"role": "system", "content": _baseline_system(requirement.dataset, mode)},
        {
            "role": "user",
            "content": _json_payload(
                {
                    "baseline": mode,
                    "instruction": (
                        f"Generate the complete workflow directly from the {method}. "
                        "Select only resource_ids that appear in candidates_by_step. "
                        "Do not call tools. Do not invent resources. Return JSON only."
                    ),
                    "requirement_id": requirement.id,
                    "dataset": requirement.dataset,
                    "query": requirement.query,
                    "hard_constraints": requirement.hard_constraints,
                    "commonsense_constraints": requirement.commonsense_constraints,
                    "task_structure": _baseline_task_context(requirement),
                    "workflow_plan": workflow_plan,
                    "output_schema": requirement.output_schema,
                    "candidates_by_step": candidates,
                }
            ),
        },
    ]


def _llm_check_repair_messages(
    requirement: Requirement,
    *,
    previous_workflow: dict[str, Any],
    checker_feedback: dict[str, Any],
    candidates: dict[str, Any],
    repair_index: int,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _baseline_system(requirement.dataset, "llm_check")},
        {
            "role": "user",
            "content": _json_payload(
                {
                    "baseline": "llm_check",
                    "instruction": (
                        "The previous workflow was rejected by the SMT-style constraint checker. "
                        "Revise the workflow to satisfy all checker feedback. "
                        "Return the full corrected JSON workflow, not a patch. "
                        "Use only resource_ids shown in candidates_by_step. Do not invent resources."
                    ),
                    "repair_index": repair_index,
                    "requirement_id": requirement.id,
                    "dataset": requirement.dataset,
                    "query": requirement.query,
                    "hard_constraints": requirement.hard_constraints,
                    "commonsense_constraints": requirement.commonsense_constraints,
                    "task_structure": _baseline_task_context(requirement),
                    "output_schema": requirement.output_schema,
                    "previous_workflow": previous_workflow,
                    "checker_feedback": {
                        "status": checker_feedback.get("status"),
                        "backend": checker_feedback.get("backend"),
                        "violations": checker_feedback.get("violations") or [],
                        "violation_details": checker_feedback.get("violation_details") or [],
                        "suggestions": checker_feedback.get("suggestions") or [],
                    },
                    "candidates_by_step": candidates,
                }
            ),
        },
    ]


def _supervisor_messages(requirement: Requirement) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _workteam_system(requirement.dataset, "supervisor")},
        {
            "role": "user",
            "content": _json_payload(
                {
                    "instruction": (
                        "Understand the user intent, extract explicit constraints, and write a task plan "
                        "for an orchestrator and a filler agent. Do not select concrete resources."
                    ),
                    "query": requirement.query,
                    "hard_constraints": requirement.hard_constraints,
                    "commonsense_constraints": requirement.commonsense_constraints,
                    "task_structure": _baseline_task_context(requirement),
                    "expected_json_keys": ["intent_summary", "constraints", "orchestrator_task", "filler_task"],
                }
            ),
        },
    ]


def _orchestrator_messages(requirement: Requirement, supervisor: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _workteam_system(requirement.dataset, "orchestrator")},
        {
            "role": "user",
            "content": _json_payload(
                {
                    "instruction": (
                        "Arrange the workflow schema from the task structure and supervisor plan. "
                        "For HSC, propose the intended function for each step. For TravelPlanner, propose day-level resource roles. "
                        "Do not select concrete resource ids."
                    ),
                    "query": requirement.query,
                    "supervisor_plan": supervisor,
                    "task_structure": _baseline_task_context(requirement),
                    "expected_json": {
                        "workflow_plan": [
                            {"step_id": "<step id>", "intent": "<step intent/function/resource role>"}
                        ]
                    },
                }
            ),
        },
    ]


def _filler_messages(
    requirement: Requirement,
    supervisor: dict[str, Any],
    orchestration: dict[str, Any],
    candidates: dict[str, Any],
    *,
    tool_report: dict[str, Any] | None = None,
    reflection: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    instruction = (
        "You are the WorkTeam filler agent. Fill the orchestrated workflow with concrete candidate resources. "
        "Use only resource_ids shown in candidates_by_step. Return a complete JSON workflow."
    )
    if reflection:
        instruction = (
            "Revise the previous WorkTeam workflow using the supervisor reflection. "
            "Fix the listed schema, grounding, and constraint problems. Use only resource_ids shown in candidates_by_step. "
            "Return the full corrected JSON workflow, not a patch."
        )
    return [
        {"role": "system", "content": _workteam_system(requirement.dataset, "filler")},
        {
            "role": "user",
            "content": _json_payload(
                {
                    "baseline": "workteam",
                    "instruction": instruction,
                    "query": requirement.query,
                    "supervisor_plan": supervisor,
                    "workflow_plan": orchestration,
                    "hard_constraints": requirement.hard_constraints,
                    "commonsense_constraints": requirement.commonsense_constraints,
                    "output_schema": requirement.output_schema,
                    "tool_report": tool_report or {},
                    "reflection": reflection or {},
                    "candidates_by_step": candidates,
                }
            ),
        },
    ]


def _rank_hsc_records_by_constraints(
    requirement: Requirement,
    records_by_step: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    ranked = {}
    for step_id, records in records_by_step.items():
        ranked[step_id] = sorted(
            records,
            key=lambda record: _hsc_record_score(requirement, record),
            reverse=True,
        )
    return ranked


def _hsc_record_score(requirement: Requirement, record: dict[str, Any]) -> float:
    attrs = record.get("candidate", {}).get("attributes", {})
    score = 0.0
    for constraint in requirement.hard_constraints:
        field = constraint.get("field")
        if not field:
            continue
        value = float(attrs.get(field, 0.0) or 0.0)
        if constraint.get("operator") in {"<", "<="}:
            score += 1.0 - value
        else:
            score += value
    score += float(record.get("candidate", {}).get("quality_score") or 0.0) * 0.05
    return score


def _hsc_tool_report(requirement: Requirement, records_by_step: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        "component_filtering_tool": "global HSC retrieval followed by QoS-aware reranking",
        "selection_guidance": [
            "Choose one service per step from the shown_candidates list.",
            "For downloads, likes, reliability, and successability, prefer larger values.",
            "For response time and waiting time, prefer smaller values.",
            "Satisfy plan-average hard constraints, not only per-step local quality.",
        ],
        "constraints": requirement.hard_constraints,
        "candidate_counts": {step_id: len(records) for step_id, records in records_by_step.items()},
    }


def _workteam_travel_tool_candidates(
    requirement: Requirement,
    *,
    limit_per_group: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    budget = _constraint_value(requirement, "budget")
    people = int(_constraint_value(requirement, "people_number") or 1)
    cuisines = list(_constraint_value(requirement, "cuisine") or [])
    transport_rule = _constraint_value(requirement, "transportation")
    room_rule = _constraint_value(requirement, "room_type")
    house_rule = _constraint_value(requirement, "house_rule")
    days = max(1, len(requirement.steps))
    per_day_budget = float(budget or 0.0) / days if budget else None
    candidates_by_step = {}
    report_steps = {}
    used_restaurant_candidates: set[Any] = set()
    used_attraction_candidates: set[Any] = set()
    for spec in requirement.steps:
        records = all_candidate_records(requirement, spec)
        grouped = {
            "transportation": [],
            "restaurant": [],
            "attraction": [],
            "accommodation": [],
        }
        for record in records:
            ctype = str(record.get("candidate_type") or "")
            if ctype in grouped:
                grouped[ctype].append(record)
        selected = {
            "transportation": _rank_travel_records(
                grouped["transportation"],
                people=people,
                transport_rule=transport_rule,
                limit=limit_per_group,
            ),
            "restaurant": _rank_travel_records(
                grouped["restaurant"],
                people=people,
                cuisines=cuisines,
                per_day_budget=per_day_budget,
                exclude=used_restaurant_candidates,
                limit=max(limit_per_group, len(cuisines) * 3 if cuisines else limit_per_group),
            ),
            "attraction": _rank_travel_records(
                grouped["attraction"],
                exclude=used_attraction_candidates,
                limit=limit_per_group,
            ),
            "accommodation": _rank_travel_records(
                grouped["accommodation"],
                people=people,
                room_rule=room_rule,
                house_rule=house_rule,
                per_day_budget=per_day_budget,
                limit=limit_per_group,
            ),
        }
        for record in selected["restaurant"][:3]:
            used_restaurant_candidates.add(record["candidate"].get("resource_id"))
        for record in selected["attraction"][:3]:
            used_attraction_candidates.add(record["candidate"].get("resource_id"))
        candidates_by_step[spec["step_id"]] = {
            key: [compact_record(record) for record in value]
            for key, value in selected.items()
            if value
        }
        report_steps[spec["step_id"]] = {
            "candidate_counts": {key: len(value) for key, value in selected.items()},
            "budget_hint": per_day_budget,
        }
    return candidates_by_step, {
        "component_filtering_tool": "Travel resource filtering by city, cost, cuisine, accommodation rules, and transportation constraints",
        "template_lookup_tool": "day template with transportation, three meals, attractions, and accommodation",
        "parameter_filling_tool": "ranked candidate lists per day and resource type",
        "global_guidance": [
            "Use different restaurants and attractions across days whenever possible.",
            "Cover all required cuisines at least once across the itinerary.",
            "Keep total estimated cost within budget.",
            "Do not add accommodation on the final day unless needed by the task.",
        ],
        "constraints": {
            "budget": budget,
            "people": people,
            "required_cuisines": cuisines,
            "transportation": transport_rule,
            "room_type": room_rule,
            "house_rule": house_rule,
        },
        "steps": report_steps,
    }


def _rank_travel_records(
    records: list[dict[str, Any]],
    *,
    people: int = 1,
    cuisines: list[str] | None = None,
    transport_rule: Any = None,
    room_rule: Any = None,
    house_rule: Any = None,
    per_day_budget: float | None = None,
    exclude: set[Any] | None = None,
    limit: int,
) -> list[dict[str, Any]]:
    exclude = exclude or set()
    ranked = sorted(
        records,
        key=lambda record: _travel_record_score(
            record,
            people=people,
            cuisines=cuisines or [],
            transport_rule=transport_rule,
            room_rule=room_rule,
            house_rule=house_rule,
            per_day_budget=per_day_budget,
            exclude=exclude,
        ),
        reverse=True,
    )
    return ranked[:limit]


def _travel_record_score(
    record: dict[str, Any],
    *,
    people: int,
    cuisines: list[str],
    transport_rule: Any,
    room_rule: Any,
    house_rule: Any,
    per_day_budget: float | None,
    exclude: set[Any],
) -> float:
    ctype = str(record.get("candidate_type") or "")
    candidate = record.get("candidate", {})
    attrs = candidate.get("attributes", {})
    rid = candidate.get("resource_id")
    score = 0.0
    if rid in exclude:
        score -= 20.0
    cost = _estimated_travel_cost(ctype, candidate, people)
    if cost is not None:
        score -= min(cost, 5000.0) / 500.0
        if per_day_budget and ctype in {"restaurant", "accommodation", "transportation"} and cost > per_day_budget:
            score -= 5.0
    if ctype == "restaurant":
        cuisine_text = str(attrs.get("Cuisines", ""))
        score += sum(4.0 for cuisine in cuisines if cuisine and cuisine in cuisine_text)
        score += float(attrs.get("Aggregate Rating") or 0.0) * 0.2
    elif ctype == "transportation":
        mode = str(candidate.get("mode") or attrs.get("mode") or attrs.get("Type") or attrs.get("Vehicle") or "")
        if transport_rule and str(transport_rule).lower() in mode.lower():
            score += 8.0
    elif ctype == "accommodation":
        room_type = str(attrs.get("room type") or "")
        rules = str(attrs.get("house_rules") or "")
        if room_rule and _norm_token(str(room_rule)) in _norm_token(room_type):
            score += 6.0
        if house_rule and str(house_rule).lower() not in rules.lower():
            score += 3.0
        score += min(float(attrs.get("maximum occupancy") or 0.0), float(people)) * 0.5
    elif ctype == "attraction":
        score += 1.0
    return score


def _estimated_travel_cost(ctype: str, candidate: dict[str, Any], people: int) -> float | None:
    attrs = candidate.get("attributes", {})
    if attrs.get("available") is False:
        return None
    if ctype == "transportation":
        return float(attrs.get("Price") or attrs.get("cost") or 0.0) * people
    if ctype == "restaurant":
        return float(attrs.get("Average Cost") or 0.0) * people
    if ctype == "accommodation":
        occupancy = float(attrs.get("maximum occupancy") or people or 1)
        rooms = 1 if occupancy <= 0 else max(1, int((people + occupancy - 1) // occupancy))
        return float(attrs.get("price") or 0.0) * rooms
    return None


def _workteam_reflection(requirement: Requirement, steps: list[dict[str, Any]], checker: ConstraintChecker) -> dict[str, Any]:
    structural_missing = []
    required_fields = list((requirement.output_schema or {}).get("step_required_fields") or [])
    if len(steps) != len(requirement.steps):
        structural_missing.append(f"Expected {len(requirement.steps)} steps, got {len(steps)}.")
    for index, spec in enumerate(requirement.steps[: len(steps)]):
        step = steps[index]
        missing = [field for field in required_fields if field not in step]
        if missing:
            structural_missing.append(f"{spec.get('step_id')} missing fields: {', '.join(missing)}.")
    check = checker.check_final(requirement, steps) if len(steps) == len(requirement.steps) else checker.rejected(structural_missing)
    violations = list(structural_missing) + list(check.get("violations") or [])
    return {
        "needs_revision": bool(violations),
        "status": check.get("status"),
        "violations": violations[:12],
        "revision_guidance": [
            "Return the full workflow with the same step_ids as the task.",
            "Use only resource_ids in candidates_by_step.",
            "Replace invalid or constraint-violating resources with alternatives from the tool-filtered candidates.",
            "Do not introduce new resource ids or omit required fields.",
        ],
    }


def _reflection_score(reflection: dict[str, Any]) -> int:
    return 100 - len(reflection.get("violations") or []) - (50 if reflection.get("needs_revision") else 0)


def _constraint_value(requirement: Requirement, ctype: str) -> Any:
    for constraint in list(requirement.hard_constraints) + list(requirement.commonsense_constraints):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    return None


def _norm_token(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _baseline_system(dataset: str, mode: str) -> str:
    if mode == "rag" and dataset.lower() != "hsc":
        mode = "direct"
    prompt = _prompt_file(dataset, f"{mode}_system")
    if prompt is not None:
        return prompt
    if dataset.lower() == "hsc":
        return (
            "You generate HSC service-composition workflows. /no_think Return exactly one JSON object with key steps. "
            "Each step must include step_id, selected_resource_id, selected_resource_name, and function. "
            "Use only candidate resource_ids supplied by the user. Prefer choices that satisfy hard QoS constraints."
        )
    if dataset.lower() == "travelplanner":
        return (
            "You generate TravelPlanner itineraries. /no_think Return exactly one JSON object with key steps. "
            "Each day step must include step_id, current_city, transportation, breakfast, lunch, dinner, attractions, and accommodation. "
            "Use only candidate resource_ids supplied by the user and satisfy budget, city, cuisine, room, and transportation constraints."
        )
    return "Return exactly one JSON object."


def _workteam_system(dataset: str, role: str) -> str:
    prompt = _prompt_file(dataset, f"workteam_{role}")
    if prompt is not None:
        return prompt
    return f"You are the WorkTeam {role} agent. /no_think Return JSON only."


def _prompt_file(dataset: str, name: str) -> str | None:
    prefix = "travel" if dataset.lower() == "travelplanner" else dataset.lower()
    path = Path("prompts/baselines") / f"{prefix}_{name}.md"
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def _normalize_steps(requirement: Requirement, raw_steps: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_steps, list):
        return []
    normalized = []
    for spec, step in zip(requirement.steps, raw_steps):
        if isinstance(step, dict):
            normalized.append(normalize_step(requirement, spec, step))
    return normalized


def _mock_steps(requirement: Requirement) -> list[dict[str, Any]]:
    steps = []
    for spec in requirement.steps:
        steps.append(heuristic_step(requirement, spec, steps))
    return steps


def _add_usage(total: dict[str, int], usage: dict[str, int]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[key] = total.get(key, 0) + int(usage.get(key, 0) or 0)


def _event_candidates(event: dict[str, Any]) -> dict[str, Any]:
    for message_key in ("filler_messages", "messages"):
        messages = event.get(message_key) or []
        if not messages:
            continue
        try:
            payload = parse_json_object(messages[-1].get("content") or "{}")
        except Exception:
            continue
        candidates = payload.get("candidates_by_step")
        if isinstance(candidates, dict):
            return candidates
    return {}


def _method_name(mode: str) -> str:
    if mode == "greedy":
        return "baseline_greedy_global"
    if mode == "rag":
        return "baseline_rag_query_global"
    if mode == "llm_check":
        return "baseline_llm_smt_feedback"
    if mode in {"direct", "workteam"}:
        return f"baseline_{mode}_planner_retrieval"
    return f"baseline_{mode}"


def _json_payload(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False, indent=2)


def _hsc_function_plan_messages(requirement: Requirement, *, mode: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _baseline_system(requirement.dataset, mode)},
        {
            "role": "user",
            "content": _json_payload(
                {
                    "baseline": mode,
                    "instruction": (
                        "Infer a coarse or fine-grained HSC function workflow from the user query only. "
                        "Do not select concrete resource ids. Do not use benchmark candidate sets. "
                        "Return JSON only."
                    ),
                    "requirement_id": requirement.id,
                    "dataset": requirement.dataset,
                    "query": requirement.query,
                    "hard_constraints": requirement.hard_constraints,
                    "task_context": _baseline_task_context(requirement),
                    "expected_json": {
                        "workflow_plan": [
                            {
                                "step_id": "<one of target_step_ids>",
                                "intent": "<short capability>",
                                "function": "<coarse or fine HSC function guess>",
                            }
                        ]
                    },
                }
            ),
        },
    ]


def _baseline_task_context(requirement: Requirement) -> dict[str, Any]:
    if requirement.dataset.lower() != "hsc":
        return requirement.task_structure
    return {
        "steps_are_given": False,
        "target_num_steps": len(requirement.steps),
        "target_step_ids": [spec.get("step_id") for spec in requirement.steps],
        "expected_step_type": "service_selection",
        "note": "Gold workflow functions and benchmark candidate sets are intentionally hidden for fair baselines.",
    }


def _workflow_plan_items(plan: dict[str, Any]) -> list[dict[str, Any]]:
    items = plan.get("workflow_plan") or plan.get("steps") or []
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _records_payload_for_hsc_steps(
    requirement: Requirement,
    records_by_step: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    return {
        spec["step_id"]: {
            "candidate_type": "model_service",
            "candidate_source": "hsc_global_catalog_retrieval",
            "required_function": None,
            "candidate_count": len(records_by_step.get(spec["step_id"], [])),
            "shown_candidates": [candidate_payload_record(record) for record in records_by_step.get(spec["step_id"], [])],
        }
        for spec in requirement.steps
    }


def _same_candidates_for_hsc_steps(requirement: Requirement, records: list[dict[str, Any]]) -> dict[str, Any]:
    return _records_payload_for_hsc_steps(
        requirement,
        {spec["step_id"]: records for spec in requirement.steps},
    )


def candidate_payload_record(record: dict[str, Any]) -> dict[str, Any]:
    from asc.baselines.candidates import compact_record

    return compact_record(record)
